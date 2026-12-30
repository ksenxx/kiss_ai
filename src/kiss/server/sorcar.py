# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The Sorcar server API and a minimal synchronous client for it.

This module is the single source of truth for the wire API of the
``kiss-web`` daemon and hosts both of its Python ends:

**The server API** — :data:`API`, :func:`validate_command`, and
:class:`ServerApi` define every command a user interface (the
remote webapp or a Python client) may send to the daemon.  Local and
remote clients speak the same JSON commands over the daemon's WSS
listener, dispatched on the ``"type"`` field, one
object per WebSocket frame.  The daemon routes every command through
:meth:`ServerApi.dispatch`, which validates it against the catalog
(answering an invalid one with an ``{"type": "error", "text": ...}``
event instead of processing it) and invokes the :class:`ServerApi`
method the command's catalog entry names.  The only exception is a
WSS connection's pre-dispatch ``auth`` handshake, serviced by
:meth:`ServerApi.authenticate`.  The user interfaces consume the
catalog through the ``media/api.js`` facade, whose methods map 1:1
onto the catalog's command names; the page's transport additionally
sends the ``auth`` handshake, itself a catalog command.

**The client API** — :func:`run` lets any process launch a task on an
already-running daemon and block until it finishes::

    from kiss.server import sorcar

    result = sorcar.run("Summarize README.md", work_dir="/path/to/repo")
    print(result.text, result.success, result.cost, result.tokens, result.steps)
    print(result.chat_id, result.task_id)  # daemon chat session / task row ids

    # Continue the same chat (the agent sees the prior task as context):
    follow_up = sorcar.run("Now fix the typos you found", chat_id=result.chat_id)

``sea_path="/path/to/my_agent.py"`` names a Sorcar
Extension Agent (SEA): a file defining one subclass of
:class:`kiss.agents.seas.base.base_sea.BaseSea` whose ``settings``
method computes the run's parameters on the daemon — e.g. a
``"model"`` key overrides *model* — while parameters it leaves out
keep the values passed to :func:`run` (see the :func:`run` docstring
for the file format).  The SEA is also the only way to give the agent
extra tools: its ``tools(tools)`` method returns the run's toolset
(the built-in tools it was given plus plain synchronous functions with
keyword-bindable, type-annotated parameters and Google-style
docstrings); with ``"tool_profile": "none"`` the list it returns and
``finish`` are the whole toolset.  The client never serializes Python
functions — the daemon loads the file itself, so the tools execute
**in the daemon process** like native agent tools::

    # my_agent.py
    from kiss.agents.seas.base.base_sea import BaseSea

    def get_temperature(city: str) -> str:
        \"\"\"Return the current temperature of a city.

        Args:
            city: Name of the city to look up.
        \"\"\"
        return lookup_sensor(city)

    class WeatherSea(BaseSea):
        def tools(self, tools):
            \"\"\"Add the temperature tool to the built-in toolset.\"\"\"
            return tools + [get_temperature]

    result = sorcar.run("What's the temperature in Paris?",
                        sea_path="my_agent.py")

The class may also define ``system_prompt(system_prompt)``,
``llm_call_hook(new_messages)``, ``tool_call_hook(name, args)`` and
``llm_response_hook(reply)``,
which the daemon applies to the run and passes to the underlying
:class:`kiss.core.kiss_agent.KISSAgent` (see
:meth:`~kiss.core.kiss_agent.KISSAgent.run`); like ``tools``, these
have no :func:`run` parameter, since a callable cannot travel the
wire.

The function speaks the daemon's JSON protocol over its local WSS
endpoint, found through ``$KISS_HOME/sorcar-local.json`` (or the file
``$KISS_SORCAR_LOCAL`` names).  The endpoint file's mode 0600
restricts the local token it
carries to the owning user, so no password is involved.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import ipaddress
import json
import logging
import math
import secrets
import time
import weakref
from collections import Counter
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol, TypeVar
from urllib.parse import urlsplit

from kiss.agents.sorcar import (
    cron_agent,
    machine_channel,
    machines,
    package_install,
    skill_install,
)

# The synchronous client half of this API lives in the sorcar layer
# (``kiss.agents.sorcar.daemon_client``) so sorcar-layer code — the
# ``run_agent`` dispatch tool and the cron scheduler — can submit
# tasks without importing ``kiss.server`` (the layering invariant in
# ``kiss.tests.agents.sorcar.test_layering_invariants``).  It is
# re-exported here unchanged: ``kiss.server.sorcar.run`` and
# ``kiss.server.sorcar.TaskResult`` stay the public client API.
from kiss.agents.sorcar.daemon_client import (
    TaskResult as TaskResult,
)
from kiss.agents.sorcar.daemon_client import (
    run as run,
)
from kiss.agents.sorcar.machines import default_name, local_machine_name
from kiss.agents.sorcar.sea_settings import file_stamp
from kiss.core.brand import PRODUCT_NAME
from kiss.core.config import machine_home
from kiss.core.remote_password import password_accepted
from kiss.core.user_config import load_config
from kiss.core.utils import is_root_dir
from kiss.server import (
    access,
    machine_brand,
    machine_load,
    machine_reboot,
    machine_specs,
    office_ai,
    sidebar_panels,
    users,
)
from kiss.server.commands import (
    PROMPT_COMMANDS,
    broadcast_to_conn,
    mode_of,
    refusal_event,
    request_generation,
    str_field,
    task_budget_event,
)
from kiss.server.remote_tabs import ROUTED_COMMANDS, RemoteTabs
from kiss.server.remote_views import VIEW_COMMANDS, RemoteViews, registered_machine
from kiss.server.signin import SigninLogin
from kiss.server.tab_registry import NO_USER, peer_user
from kiss.server.tips import TIPS_OPT_OUT_MARKER
from kiss.server.user_browser import UserBrowser
from kiss.server.vscode_retired import NOTICE_ID as VSCODE_RETIRED_NOTICE_ID
from kiss.server.vscode_retired import dismiss_vscode_retired_notice

logger = logging.getLogger(__name__)

K = TypeVar("K")
"""The key of a pending-reply dict (see :meth:`ServerApi._spawn_after`)."""

HISTORY_FIRST_WAIT = 3.0
"""Seconds a ``ready``'s transcript replay waits for the connection's CHATS page.

See :meth:`ServerApi.await_history_reply`; a second past the merged
history's own wait for a machine that does not answer
(:data:`~kiss.agents.sorcar.machines.HISTORY_FANOUT_WAIT`).
"""

HISTORY_AHEAD_WAIT = 0.5
"""Seconds the replies of a ``ready`` wait for this daemon's own CHATS rows.

See :meth:`ServerApi.await_own_history`; the rows of a page take a few
milliseconds, and a daemon that needs longer answers the ``ready`` first.
"""


def _write_tips_opt_out_marker(opt_out: bool) -> None:
    """Create (``opt_out``) or remove the tips opt-out marker file.

    Best-effort: an unwritable ``$KISS_HOME`` only means the tips
    window may show again, so no error surfaces to the user.

    Args:
        opt_out: True to record the opt-out, False to forget it.
    """
    marker = machine_home() / TIPS_OPT_OUT_MARKER
    try:
        if opt_out:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
        else:
            marker.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not update %s: %s", marker, exc)


def _job_dir_is_contained(
    job_dir: Path, discovered: dict[str, Path],
) -> bool:
    """Return whether *job_dir* resolves inside a recognized job root.

    ``discover_job_dirs`` follows directory symlinks, so a
    ``jobs/job_link`` entry pointing outside every ``.kiss.artifacts/jobs``
    root would still appear in its result.  This guard resolves *job_dir*
    and requires the resolved path to live directly beneath one of the
    genuine job roots (the parent directories of the discovered entries),
    rejecting symlinks that escape the tree.

    Args:
        job_dir: The candidate job directory from ``discover_job_dirs``.
        discovered: The full ``discover_job_dirs`` mapping, whose values'
            parents form the set of legitimate job roots.

    Returns:
        ``True`` when *job_dir* resolves to a direct child of a recognized
        job root, ``False`` otherwise.
    """
    try:
        resolved = job_dir.resolve()
    except OSError:
        return False
    allowed_roots = set()
    for entry in discovered.values():
        try:
            allowed_roots.add(entry.parent.resolve())
        except OSError:
            continue
    return resolved.parent in allowed_roots


class Need(NamedTuple):
    """What the sender of a command must be allowed to do with something the command names.

    Attributes:
        field: The command's field that holds the id of a task, a chat
            or a project; or a list of ids, of which the daemon then
            keeps the ones the sender may use.
        kind: ``"task"``, ``"chat"`` or ``"project"``.
        mode: What the sender needs on it: ``access.READ``,
            ``access.FULL`` or ``access.OWNER``.  Somebody who has
            ``access.ASK`` is refused what takes ``access.FULL``.
    """

    field: str
    kind: str
    mode: str


@dataclass(frozen=True)
class ApiCommand:
    """One command of the Sorcar server API.

    Attributes:
        name: The wire value of the command's ``"type"`` field.
        required: Fields that must be present (and non-``None``) on
            the command for the daemon to accept it.
        handler: Name of the :class:`ServerApi` method that services
            the command — the actual code API entry point a client
            command invokes.  ``"forward"`` (the default) routes the
            command to the backend agent server unchanged.
        guest: Whether a guest (an allowed user who signed in, not the
            owner of the machine) may send the command.  ``False``
            unless a guest needs it: what is about the machine (its
            settings, users, tunnel, machines, updates, skills,
            packages, schedule, browser and default folder) is the
            owner's.
        needs: What the sender must be allowed to do with what the
            command names by id, checked before the handler runs
            (:meth:`ServerApi._access_refusal`).  A command that acts on what
            a tab shows, or names its object some other way, is checked
            by its handler instead.
        store: Whether the command works on its sender's own files
            (settings, keys, folders, programs).  A guest's then runs
            while the guest's store is held open, and is refused while
            this machine cannot keep stores or confine programs.  A
            command that only shows history needs no store.
        daemon: Whether the command is a daemon's own business with
            this one: what another daemon that has this machine
            registered sends on its own account, naming no user, and
            is answered with nothing of anybody's
            (:meth:`ServerApi._stamp_sender`).  ``False`` for every
            command that is somebody's to send.
    """

    name: str
    required: tuple[str, ...] = ()
    handler: str = "forward"
    guest: bool = False
    needs: tuple[Need, ...] = ()
    store: bool = False
    daemon: bool = False


_TASK_READ = Need("taskId", "task", access.READ)
_TASK_OWNER = Need("taskId", "task", access.OWNER)
_CHAT_READ = Need("chatId", "chat", access.READ)
_CHAT_OWNER = Need("chatId", "chat", access.OWNER)
_PROJECT_OWNER = Need("projectId", "project", access.OWNER)


API: dict[str, ApiCommand] = {c.name: c for c in (
    # A message to a chat: its handler checks what the tab shows, and
    # the chat, the task and the project the command names
    # (``kiss.server.commands``).
    ApiCommand("run", required=("prompt",), guest=True, store=True),
    ApiCommand("submit", required=("prompt",), handler="submit", guest=True, store=True),
    ApiCommand("appendUserMessage", required=("prompt",), guest=True),
    ApiCommand("stop", guest=True),
    ApiCommand("interruptTool", required=("tabId",), guest=True),
    ApiCommand("deleteSteerMessage", required=("tabId", "promptIds"), guest=True),
    ApiCommand("editSteerMessage", required=("tabId", "promptIds", "text"), guest=True),
    ApiCommand("forceSteerMessage", required=("tabId", "promptIds"), guest=True),
    ApiCommand("userAnswer", required=("answer",), guest=True),
    ApiCommand("newChat", guest=True),
    ApiCommand("openTab", required=("tabId",), guest=True),
    ApiCommand("closeTab", required=("tabId",), guest=True),
    # Its handler checks the chat and the task it names
    # (``_cmd_resume_session``): the resumes the daemon builds at
    # ``ready`` do not pass through here, and a refused replay is to
    # end with ``replayDone``.
    ApiCommand("resumeSession", handler="resume_session", guest=True),
    ApiCommand("ready", handler="ready", guest=True),
    ApiCommand("getHistory", handler="get_history", guest=True),
    ApiCommand(
        "getTaskUsage", required=("taskIds",), guest=True,
        needs=(Need("taskIds", "task", access.READ),),
    ),
    ApiCommand("getAdjacentTask", required=("direction",), guest=True),
    ApiCommand(
        "setFavorite", required=("taskId", "isFavorite"), guest=True, needs=(_TASK_OWNER,),
    ),
    ApiCommand(
        "setChatSummary", required=("chatId", "summary"), guest=True, needs=(_CHAT_OWNER,),
    ),
    ApiCommand(
        "setChatFavorite", required=("chatId", "isFavorite"), guest=True, needs=(_CHAT_OWNER,),
    ),
    ApiCommand("setPinned", required=("taskId", "isPinned"), guest=True, needs=(_TASK_OWNER,)),
    ApiCommand(
        "setChatPinned", required=("chatId", "isPinned"), guest=True, needs=(_CHAT_OWNER,),
    ),
    ApiCommand("getTaskTags", required=("taskId",), guest=True, needs=(_TASK_READ,)),
    ApiCommand("setTaskTags", required=("taskId", "tags"), guest=True, needs=(_TASK_OWNER,)),
    # ``maxBudget`` is not required here: its handler answers a missing
    # or malformed one with the ``taskBudget`` the page waits for.  It
    # takes ``full``, not ``owner``: the user a task runs for has that
    # much in a chat that is shared with them.  The handler refuses
    # whoever has it and neither owns the task nor sent it
    # (``access.budget_refusal``).
    ApiCommand(
        "setTaskBudget", required=("taskId",), guest=True,
        needs=(Need("taskId", "task", access.FULL),),
    ),
    ApiCommand("deleteTask", required=("taskId",), guest=True, needs=(_TASK_OWNER,)),
    ApiCommand("deleteChat", required=("chatId",), guest=True, needs=(_CHAT_OWNER,)),
    ApiCommand("getProjects", guest=True),
    # The project is named inside ``project``: its handler checks it,
    # and reads the sender's own API keys to tell which the project
    # overrides.
    ApiCommand("saveProject", required=("project",), guest=True, store=True),
    ApiCommand("deleteProject", required=("projectId",), guest=True, needs=(_PROJECT_OWNER,)),
    ApiCommand(
        "setProjectPinned", required=("projectId", "pinned"), guest=True,
        needs=(_PROJECT_OWNER,),
    ),
    ApiCommand(
        "setChatProject", required=("chatId", "projectId"), guest=True,
        needs=(_CHAT_OWNER, Need("projectId", "project", access.FULL)),
    ),
    ApiCommand("openExternal", required=("url",)),
    ApiCommand("getInputHistory", guest=True),
    ApiCommand("getSeaCommands", guest=True),
    ApiCommand("getWelcomeInfo", handler="get_welcome_info", guest=True),
    ApiCommand("getBrandLogos", handler="get_brand_logos", guest=True),
    ApiCommand("activeTasksQuery", handler="active_tasks_query", guest=True),
    ApiCommand("getModels", guest=True, store=True),
    ApiCommand("selectModel", required=("model",), guest=True),
    ApiCommand("getConfig", guest=True, store=True),
    ApiCommand("saveConfig", required=("config",), guest=True, store=True),
    ApiCommand("getMyModels"),
    ApiCommand("getClaudeCodeStatus"),
    ApiCommand("getClaudeCodeUsage"),
    ApiCommand("getCodexStatus"),
    ApiCommand("startCodexLogin"),
    ApiCommand("getTunnelStatus", handler="get_tunnel_status", guest=True),
    ApiCommand("setTunnelMode", required=("mode",), handler="set_tunnel_mode"),
    ApiCommand("startTunnelLogin", required=("provider",), handler="start_tunnel_login"),
    ApiCommand("cancelTunnelLogin", handler="cancel_tunnel_login"),
    ApiCommand("tunnelLogout", handler="tunnel_logout"),
    ApiCommand("saveMyModel", required=("name",)),
    ApiCommand("deleteMyModel", required=("name",)),
    # A guest's own, in the guest's store (``MY_INJECTION.md``).
    ApiCommand("addTrick", required=("text",), guest=True, store=True),
    ApiCommand("deleteTrick", required=("text",), guest=True, store=True),
    ApiCommand("editTrick", required=("text", "newText"), guest=True, store=True),
    # The link that shows KISS Office to the sender (``kiss.server.office``).
    ApiCommand("officeOpen", guest=True),
    # A .doc, .xls or .ppt file converted to what KISS Office opens
    # (``kiss.server.office_convert``).
    ApiCommand(
        "officeConvert", required=("request", "name", "data"), handler="office_convert", guest=True,
    ),
    # The link that shows KISS Connect to the sender, and the sender's connectors brought in
    # step with the accounts it has of the sender (``singularity.connect.hosted_client``).
    ApiCommand("connectOpen", guest=True, store=True),
    ApiCommand("connectSync", guest=True, store=True),
    # What the sender has at Google, copied into the sender's KISS Drive with the sender's
    # sign-in of KISS Connect, and what the page did with the files that the syncs stored for
    # it to make documents of (``singularity.connect.google_sync``).
    ApiCommand("googleSync", required=("app",), guest=True, store=True),
    ApiCommand("googleSyncNote", required=("app",), guest=True, store=True),
    # A chat the office's page asks one of the sender's models, or what was said to the page for
    # the sender's speech-to-text to write down (``kiss.server.office_ai``): a guest's runs on
    # the models the guest may use, with the keys in the guest's store, and is the guest's spend.
    ApiCommand("officeAi", required=("op", "bridge"), guest=True, store=True),
    ApiCommand("browserOpen"),
    ApiCommand("browserClose", required=("tab_id",)),
    ApiCommand("browserNavigate", required=("tab_id", "action")),
    ApiCommand("browserInput", required=("tab_id", "event")),
    ApiCommand("browserViewport", required=("tab_id",)),
    ApiCommand("browserFrameAck", required=("tab_id",)),
    ApiCommand("browserList"),
    # A guest's shell, files and git run confined (``kiss.core.guest``).
    ApiCommand(
        "terminalOpen", required=("tab_id",), handler="terminal_open", guest=True, store=True,
    ),
    ApiCommand(
        "terminalInput", required=("tab_id", "data"), handler="terminal_input",
        guest=True, store=True,
    ),
    ApiCommand(
        "terminalResize",
        required=("tab_id", "cols", "rows"),
        handler="terminal_resize",
        guest=True,
        store=True,
    ),
    ApiCommand(
        "terminalClose", required=("tab_id",), handler="terminal_close", guest=True, store=True,
    ),
    ApiCommand("setWorkDir", required=("workDir",), handler="set_work_dir"),
    ApiCommand("pickWorkDir", required=("tabId", "workDir"), guest=True, store=True),
    ApiCommand("setMachine", required=("machine",)),
    ApiCommand(
        "getMachineWorkDirs", required=("machine",), handler="get_machine_work_dirs"
    ),
    ApiCommand("getFiles", required=("prefix",), guest=True, store=True),
    ApiCommand("recordFileUsage", required=("path",), guest=True, store=True),
    ApiCommand("openFile", required=("path",), handler="open_file", guest=True, store=True),
    ApiCommand(
        "saveFile", required=("path", "content"), handler="save_file", guest=True, store=True,
    ),
    ApiCommand("openInBrowser", required=("path",), handler="open_in_browser"),
    ApiCommand(
        "openWithDefaultApp", required=("path",), handler="open_with_default_app"
    ),
    ApiCommand(
        "stageHtmlView", required=("token", "html"), handler="stage_html_view", guest=True,
    ),
    ApiCommand(
        "checkPaths", required=("paths",), handler="check_paths", guest=True, store=True,
    ),
    ApiCommand(
        "getReplayImage", required=("taskId", "index"), handler="get_replay_image",
        guest=True, needs=(_TASK_READ,),
    ),
    ApiCommand(
        "getTaskEvents", required=("taskId",), handler="get_task_events", guest=True,
        needs=(_TASK_READ,),
    ),
    ApiCommand(
        "getTaskTimeline", required=("taskId",), handler="get_task_timeline", guest=True,
        needs=(_TASK_READ,),
    ),
    # Its handler checks the chat its tab shows.
    ApiCommand("getTaskUpdate", handler="get_task_update", guest=True),
    ApiCommand("getCronJobs", handler="get_cron_jobs"),
    ApiCommand("cronAction", required=("action",), handler="cron_action"),
    # A guest's is answered by the daemon of several users, with that guest's own list.
    ApiCommand("getMachines", handler="get_machines", guest=True),
    ApiCommand("getMachineLoad", handler="get_machine_load"),
    ApiCommand("machineAction", required=("action", "name"), handler="machine_action"),
    # Sent by a machine over its link as its own, never by a page: the
    # machines it has added since, and the end of the link.
    ApiCommand("machineIntroduce", required=("cards",), handler="machine_introduce", daemon=True),
    ApiCommand("machineForget", handler="machine_forget", daemon=True),
    # A guest's own sign-ins, in the guest's store.
    ApiCommand("getAppsStatus", handler="get_apps_status", guest=True, store=True),
    ApiCommand(
        "appAction", required=("action", "app"), handler="app_action", guest=True, store=True,
    ),
    ApiCommand("getSkills", handler="get_skills"),
    ApiCommand("searchSkills", handler="search_skills"),
    ApiCommand("installSkill", required=("id",), handler="install_skill"),
    ApiCommand("deleteSkill", required=("name", "source"), handler="delete_skill"),
    ApiCommand("getPackages", required=("kind",), handler="get_packages"),
    ApiCommand("searchPackages", required=("kind",), handler="search_packages"),
    ApiCommand(
        "installPackage", required=("kind", "id", "repo", "ref", "path", "name"),
        handler="install_package",
    ),
    ApiCommand("deletePackage", required=("kind", "name"), handler="delete_package"),
    ApiCommand("getSpendReport", handler="get_spend_report", guest=True),
    ApiCommand("getRecommendations", handler="get_recommendations"),
    ApiCommand(
        "recommendationClicked", required=("task", "position", "shown"),
        handler="recommendation_clicked",
    ),
    ApiCommand("recommendationSeen", required=("task",), handler="recommendation_seen"),
    ApiCommand("listDir", handler="list_dir", guest=True, store=True),
    ApiCommand("gitStatus", handler="git_status", guest=True, store=True),
    ApiCommand("gitLog", handler="git_log", guest=True, store=True),
    ApiCommand("gitShow", required=("sha",), handler="git_show", guest=True, store=True),
    ApiCommand(
        "gitAction", required=("action", "sha"), handler="git_action", guest=True, store=True,
    ),
    ApiCommand(
        "fsAction", required=("action", "path"), handler="fs_action", guest=True, store=True,
    ),
    # The export of a chat as a page: for whoever may read the chat.
    ApiCommand(
        "shareChat", required=("chatId", "html"), handler="share_chat", guest=True,
        needs=(_CHAT_READ,),
    ),
    # Its optional ``taskId`` narrows the export to one task, which the
    # handler then loads by that id alone.
    ApiCommand(
        "shareChatTasks", required=("chatId",), handler="share_chat_tasks", guest=True,
        needs=(_CHAT_READ, _TASK_READ),
    ),
    ApiCommand("complete", required=("query",), guest=True, store=True),
    # The git buttons of a tab: their handlers let only the owner of
    # the chat the tab shows.
    ApiCommand(
        "worktreeAction", required=("action",), handler="worktree_action", guest=True,
        store=True,
    ),
    ApiCommand("autocommitAction", handler="autocommit_action", guest=True, store=True),
    ApiCommand("createPrAction", handler="create_pr_action", guest=True, store=True),
    ApiCommand("auth", handler="auth", guest=True),
    ApiCommand("runUpdate", handler="run_update"),
    ApiCommand("updateModels", handler="update_models"),
    ApiCommand("snoozeUpdate", handler="snooze_update"),
    ApiCommand("updateWhenIdle", handler="update_when_idle"),
    ApiCommand("ping", handler="ping", guest=True, daemon=True),
    ApiCommand("serverReset", handler="server_reset"),
    ApiCommand(
        "voiceTranscribe", required=("audio",), handler="voice_transcribe", guest=True,
        store=True,
    ),
    ApiCommand(
        "voiceStream", required=("round", "audio"), handler="voice_stream", guest=True,
        store=True,
    ),
    ApiCommand("tipsOptOut", handler="tips_opt_out"),
    ApiCommand("dismissNotice", required=("id",), handler="dismiss_notice"),
    ApiCommand("signinLogin", required=("provider",), handler="signin_login"),
    ApiCommand("signinPaste", required=("text",), handler="signin_paste"),
    ApiCommand("signinCancel", handler="signin_cancel"),
    # Sent by another daemon on a stream it dialled, never by a page;
    # see ``kiss.server.user_browser``.
    ApiCommand("userBrowserOpened", required=("requestId",), handler="user_browser_answer"),
    ApiCommand("userChromeResult", required=("requestId",), handler="user_browser_answer"),
    ApiCommand(
        "userBrowserLoopback", required=("requestId", "port", "target"),
        handler="user_browser_loopback",
    ),
)}
"""Every command the daemon accepts, keyed by wire name.

Each entry binds the wire name to the :class:`ServerApi` method
(``handler``) that services it, making the catalog the single routing
table for the server's code API.  ``auth`` is serviced by
:meth:`ServerApi.authenticate` during the WSS handshake, BEFORE the
per-connection dispatch loop starts; an ``auth`` frame that leaks
into an already-authenticated connection's dispatch is accepted and
discarded.

This is the catalog of a daemon that serves one user
(:attr:`ServerApi.commands`).  The commands of the private features
are no part of it: the catalog of a daemon that has them is that of
its own :class:`ServerApi` subclass.
"""

def validate_command(cmd: Any, commands: Mapping[str, ApiCommand] = API) -> str | None:
    """Validate one client command against a server API catalog.

    Args:
        cmd: The parsed JSON value received from a client.
        commands: The catalog of the daemon that received it
            (:attr:`ServerApi.commands`).

    Returns:
        ``None`` when *cmd* is a valid API command, otherwise a
        human-readable error string (unknown command name or missing
        required field).
    """
    if not isinstance(cmd, dict):
        return "Invalid command: expected a JSON object"
    name = cmd.get("type")
    if not isinstance(name, str) or not name:
        return "Invalid command: missing 'type'"
    spec = commands.get(name)
    if spec is None:
        return f"Unknown command: {name}"
    missing = [
        f for f in spec.required
        if cmd.get(f) is None
        # A tab id names a tab: blank or not a string, the command has
        # none (``""`` is a valid value of the other required fields,
        # a ``saveFile`` of an emptied file say).
        or (f == "tabId" and not (isinstance(cmd[f], str) and cmd[f].strip()))
    ]
    if missing:
        return f"Invalid {name} command: missing {', '.join(missing)}"
    return None


def translate_client_command(cmd: dict[str, Any]) -> dict[str, Any]:
    """Translate a chat-page wire command into a backend command.

    The chat page (``media/main.js``) speaks the wire dialect of
    this API; the backend agent server expects slightly different
    field names for one command.  Translation applied:

    * ``resumeSession`` → renames the ``id`` field to ``chatId``

    (``media/main.js`` posts ``userAnswer`` directly, so no
    ``userActionDone`` rewrite is needed here.)

    Args:
        cmd: Raw command dictionary received from a client.

    Returns:
        The (possibly copied and modified) command dictionary ready
        for the backend agent server (``AgentServer._handle_command``).
    """
    cmd_type = cmd.get("type", "")
    if cmd_type == "resumeSession" and "id" in cmd and "chatId" not in cmd:
        out = dict(cmd)
        out["chatId"] = out.pop("id")
        return out
    return cmd


def passwords_equal(a: str, b: str) -> bool:
    """Compare two secrets (the local token) in constant time."""
    return secrets.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def is_loopback_ip(ip: str) -> bool:
    """Return True when *ip* is an IPv4/IPv6 loopback address.

    A loopback TCP peer on the public port is the local ``cloudflared``
    tunnel relaying a remote visitor, or a process (a browser, a
    Python client) on this host.  IPv6-mapped IPv4 loopback
    (``::ffff:127.0.0.1``) counts too.  A malformed / empty string is
    not loopback.

    Args:
        ip: A textual IP address (no port).

    Returns:
        True when *ip* parses to a loopback address.
    """
    try:
        parsed = ipaddress.ip_address(ip)
    except ValueError:
        return False
    mapped = getattr(parsed, "ipv4_mapped", None)
    if mapped is not None:
        parsed = mapped
    return parsed.is_loopback


def _request_origin(websocket: Any) -> str:
    """Return the ``Origin`` header of *websocket*'s upgrade request, ``""`` when it has none."""
    request = getattr(websocket, "request", None)
    headers = getattr(request, "headers", None)
    return headers.get("Origin", "") if headers is not None else ""


def _is_loopback_origin(origin: str, port: int | None = None) -> bool:
    """Whether *origin* is a plain ``http://`` origin of ``localhost`` or a loopback IP on *port*.

    An origin is the tuple (scheme, host, port): a page served by another
    local server on another port (``http://localhost:3000``) does not skip
    the password, and neither does an ``https://`` page even on this port
    (:meth:`ServerApi._is_loopback_browser`).  *port* is the local TCP port
    of the connection; ``None`` skips the port check.
    """
    try:
        parsed = urlsplit(origin)
        origin_port = parsed.port
    except ValueError:
        return False
    if origin_port is None:
        origin_port = 80 if parsed.scheme == "http" else None
    host = parsed.hostname or ""
    return (
        parsed.scheme == "http"
        and (host == "localhost" or is_loopback_ip(host))
        and (port is None or origin_port == port)
    )


def _is_daemon_origin(origin: str, port: int | None = None) -> bool:
    """Whether *origin* is this daemon's own loopback web page (``http://`` or ``https://``).

    The listener serves plain HTTP and TLS on the same loopback port, so
    ``https://127.0.0.1:<port>`` is this daemon's own page just as
    ``http://127.0.0.1:<port>`` is, while another port is another local
    server.  Unlike :func:`_is_loopback_origin`, this never decides who
    skips a configured password; it only tells this daemon's own pages
    apart from foreign ones when no password is set.
    """
    try:
        parsed = urlsplit(origin)
        origin_port = parsed.port
    except ValueError:
        return False
    if origin_port is None:
        origin_port = {"http": 80, "https": 443}.get(parsed.scheme)
    host = parsed.hostname or ""
    return (
        parsed.scheme in ("http", "https")
        and (host == "localhost" or is_loopback_ip(host))
        and (port is None or origin_port == port)
    )


def _local_port(websocket: Any) -> int | None:
    """Return the local TCP port of *websocket*'s accepted socket, or ``None``."""
    addr = getattr(websocket, "local_address", None)
    if isinstance(addr, tuple) and len(addr) >= 2 and isinstance(addr[1], int):
        return addr[1]
    return None


AuthKind = Literal["local", "loopback", "remote"]
"""How a connection authenticated: local token, loopback browser or remote password."""


@dataclass(frozen=True)
class Auth:
    """The outcome of a successful ``auth`` handshake.

    Attributes:
        kind: ``"local"`` for a token-authenticated loopback client or
            key-authenticated machine connection, ``"loopback"`` for a
            direct loopback peer admitted on a non-``local_only`` daemon
            without a password and with no local privileges (either a
            loopback browser, or a direct non-browser loopback peer when
            no ``remote_password`` is configured),
            ``"remote"`` for a password- or guest-token-authenticated
            one.
        link: The peer is another daemon's
            :class:`~kiss.agents.sorcar.machines.MachineLink` request
            socket (``"link": true`` in its sealed finish frame for a
            machine connection, or in its ``auth`` frame for other
            clients): it is answered, and told global events, but left
            out of the task-event fan-out (see
            :meth:`~kiss.server.web_server.WebPrinter.add_client`).
        parts: The peer joins the parts of a big frame
            (``"parts": true`` in its ``auth`` frame, or in its sealed
            finish frame for a machine connection: the webapp's
            ``transport.js``, a ``MachineLink``, ``daemon_client``):
            a frame above :data:`~kiss.agents.sorcar.local_endpoint.PART_CHARS`
            is sent to it as separate ``part`` frames
            (:func:`~kiss.agents.sorcar.local_endpoint.frame_parts`),
            whole to any other client.
        bundle: The peer takes several frames in one (``"bundle": true``,
            named where ``parts`` is: the webapp's ``transport.js``, a
            machine's stream of a tab, ``daemon_client``): the frames
            that queue for it behind a send go out as one bundle
            (:func:`~kiss.agents.sorcar.local_endpoint.bundle_frame`),
            one by one to any other client.
        slices: The peer gathers the slices of a transcript
            (``"slices": true``, named where ``parts`` is, by the same
            three): a frame whose long ``events`` list makes it a
            :class:`~kiss.agents.sorcar.local_endpoint.Transcript` is
            sent to it as that transcript's slices, in parts or whole
            to any other client.
        views: The peer shows no chat tab (``"views": true``, named
            where ``parts`` is: a machine's stream of this machine's
            terminals and browser pages): nothing that is sent for a
            chat tab is sent to it.
        password: The stored password a ``"remote"`` client was
            admitted with (``""`` for the other kinds).  The transport
            shuts the session out once another one is in force.
        token: For a guest, a ``"remote"`` client admitted with the
            session token of an allowed user instead of the password
            (:mod:`kiss.server.users`), the SHA-256 of that token;
            ``""`` for every other client.  The transport shuts the
            session out once the token gets nobody in any more.
        user_browser: The id of the daemon that dialled the connection
            as a stream and serves this daemon's requests for the
            browser of its machine on it (a string ``"userBrowser"``
            in its sealed finish frame for a machine connection, or in
            its ``auth`` frame for other clients, see
            :mod:`kiss.server.user_browser`); ``""`` for every other
            peer.
        machine: The public signing key of the registered machine whose
            link or stream the connection is, admitted by the handshake
            of :mod:`kiss.agents.sorcar.machine_channel` (a ``"local"``
            client); empty for every other peer.  Such a connection's
            ``link``, ``parts``, ``bundle``, ``slices``, ``views`` and
            ``user_browser`` are those of the machine's sealed finish,
            not of its ``auth`` frame, which anybody between the two
            machines may have written.
    """

    kind: AuthKind
    link: bool = False
    parts: bool = False
    bundle: bool = False
    slices: bool = False
    views: bool = False
    password: str = ""
    user_browser: str = ""
    token: str = ""
    machine: bytes = b""


def _auth_result(
    kind: AuthKind, msg: Any, password: str = "", token: str = "", machine: bytes = b"",
) -> Auth:
    """Return the :class:`Auth` of an accepted ``auth`` frame *msg* (a machine's: its finish)."""
    fields = msg if isinstance(msg, dict) else {}
    link = fields.get("link") is True
    daemon = fields.get("userBrowser")
    return Auth(
        kind, link=link, parts=fields.get("parts") is True,
        bundle=fields.get("bundle") is True, slices=fields.get("slices") is True,
        views=fields.get("views") is True, password=password,
        user_browser=daemon if isinstance(daemon, str) and not link else "", token=token,
        machine=machine,
    )


def _auth_ok(local: bool, proof: str = "", zstd: bool = False) -> str:
    """Return the ``auth_ok`` frame for an accepted auth or password-enrolment proof.

    ``echoesGeneration`` tells a machine link (``machines.MachineLink``)
    that this daemon echoes a request's ``generation`` on the replies it
    also pushes unasked (``myModelsData``, ``machines``; see
    :func:`~kiss.server.commands.request_generation`), so the link may
    take only the echoing frame for its answer.  A link to an older
    daemon, told nothing, keeps taking the first frame of the type.

    Args:
        local: ``True`` for a local-token client, a registered machine
            link, or an enrolling machine whose password proof just
            succeeded (in the enrolment case the server then reads the
            enrolment request and closes the one-shot socket without
            returning a persistent :class:`Auth`); ``False`` otherwise.
        proof: This daemon's proof that it knows the remote password,
            for a machine that enrols with it (:meth:`Session.proof
            <kiss.agents.sorcar.machine_channel.Session.proof>`).
        zstd: Whether to tell an admitted machine that this daemon
            opens Zstandard (:data:`machine_channel.ZSTD
            <kiss.agents.sorcar.machine_channel.ZSTD>`), so its link
            may seal with it.
    """
    frame: dict[str, Any] = {"type": "auth_ok", "local": local, "echoesGeneration": True}
    if proof:
        frame["proof"] = proof
    if zstd:
        frame["zstd"] = True
    return json.dumps(frame)


def _carries_hello(msg: Any) -> bool:
    """Whether *msg* is the ``auth`` frame of another machine's link: one that carries a hello."""
    return isinstance(msg, dict) and msg.get("type") == "auth" and "machine" in msg


def _machine_refused(reason: str, code: str = "") -> dict[str, Any]:
    """Return the frame that refuses another machine's link.

    Args:
        reason: Why, in words for the user of that machine.
        code: ``"password"`` when the machine did not prove that it
            knows the remote password; empty otherwise.
    """
    refusal = {"type": machine_channel.REFUSAL_TYPE, "reason": reason}
    if code:
        refusal["code"] = code
    return refusal


def _answered_hello(
    hello: machine_channel.Hello,
) -> tuple[dict[str, Any], machine_channel.Session]:
    """Answer *hello* with this machine's signing key (blocking: the key files, the signature).

    Returns:
        The answer to send in the clear and the session it starts
        (:func:`machine_channel.answer
        <kiss.agents.sorcar.machine_channel.answer>`).

    Raises:
        machines.MachineError: This machine has no usable key.
        machine_channel.ChannelError: Nothing can be sealed to the hello's key.
    """
    return machine_channel.answer(hello, machines.own_key())


def _enrolment_reply(
    backend: ServerBackend, session: machine_channel.Session, proof: object, key: bytes,
    request: object,
) -> dict[str, Any]:
    """Carry out the enrolment *request* of a machine that showed *proof*; return the reply.

    The remote password is read again, as stored now: the machine
    proved it up to 30 s ago, before it sent the request, and one
    changed since then enrols nobody who knew the old one.  Blocking
    (``config.json``, the registry).

    Args:
        backend: The daemon (``RemoteAccessServer``).
        session: The session of the machine's handshake.
        proof: Its proof of the password, from its first sealed message.
        key: The public key that signed the handshake: the request must
            be that machine's own.
        request: The ``request`` of its ``machineEnrol``.

    Returns:
        The reply of
        :meth:`~kiss.server.web_server.RemoteAccessServer._admit_enrolment`,
        or ``{"error": text}`` when the proof is none of the password
        any more: nothing changed then.
    """
    password = load_config().get("remote_password", "")
    if not password or not session.proves(password, True, proof):
        logger.warning("Refusing an enrolment: the remote password changed since it was proved")
        return {"error": _WRONG_ENROL_PASSWORD}
    return backend._admit_enrolment(request, machine_channel.encoded(key))


def _introduced(key: str, cards: object, spread: object) -> dict[str, Any]:
    """Register the machines of *cards* for the linked machine with the key *key*.

    The card of *key* itself, when *cards* has one, is that machine's
    own word of where it is dialled: the link proved the key, so the
    address registered for the machine is replaced by it
    (``sender`` of :func:`~kiss.agents.sorcar.machines.register_cards`).

    Args:
        key: The key the sender's link was admitted with; empty for a
            sender that is no linked machine, which is refused.
        cards: The ``cards`` of its ``machineIntroduce`` command.
        spread: The ``spread`` of the command: the keys of the
            machines registered here that are owed the cards as well
            (:func:`~kiss.agents.sorcar.machines.register_cards`);
            an empty list for a command that names none.

    Returns:
        The ``machineIntroduced`` reply (:meth:`ServerApi.machine_introduce`).
    """
    reply: dict[str, Any] = {"type": "machineIntroduced", "added": [], "error": ""}
    try:
        if not key:
            raise machines.MachineError(_LINKS_ONLY)
        if not isinstance(cards, list) or len(cards) > machines.MAX_CARDS:
            raise machines.MachineError("an introduction is a list of not too many cards")
        if (
            not isinstance(spread, list) or len(spread) > machines.MAX_CARDS
            or not all(isinstance(told, str) for told in spread)
        ):
            raise machines.MachineError("the machines to tell are a list of not too many keys")
        own = next(
            (card for card in cards if isinstance(card, dict) and card.get("key") == key), None,
        )
        if own is not None:
            cards = [card for card in cards if card is not own]
        reply["added"] = machines.register_cards(cards, sender=own, tell=spread)
    except machines.MachineError as exc:
        reply["error"] = str(exc)
    return reply


def _forgotten(key: str) -> dict[str, Any]:
    """Remove the registered machine with the key *key*, the one its link was admitted with.

    Args:
        key: The key; empty for a sender that is no linked machine,
            which is refused.

    Returns:
        The ``machineForgotten`` reply (:meth:`ServerApi.machine_forget`).
    """
    reply = {"type": "machineForgotten", "name": "", "error": ""}
    try:
        if not key:
            raise machines.MachineError(_LINKS_ONLY)
        reply["name"] = machines.forget_key(key)
    except machines.MachineError as exc:
        reply["error"] = str(exc)
    return reply


def _frame_token(msg: Any) -> str:
    """Return the ``token`` of the ``auth`` frame *msg*: ``""`` unless it is a string."""
    token = msg.get("token", "") if isinstance(msg, dict) else ""
    return token if isinstance(token, str) else ""


def _is_legacy_vscode_client(websocket: Any) -> bool:
    """Whether *websocket* looks like the retired VS Code extension's client.

    The extension's hand-written WebSocket client (``AgentClient.ts``)
    authenticated with the local token and sent neither a
    ``User-Agent`` nor an ``Origin`` request header on its upgrade
    request; a browser sends both and the Python ``websockets`` client
    sends ``User-Agent: Python/...``.  So a token client whose upgrade
    request carries neither header is taken for the extension.

    Args:
        websocket: The server connection (its ``request.headers`` is
            the HTTP upgrade request's header map).

    Returns:
        True when the upgrade request has neither header.
    """
    request = getattr(websocket, "request", None)
    headers = getattr(request, "headers", None)
    if headers is None:
        return False
    return not headers.get("User-Agent") and not headers.get("Origin")


def _vscode_retired_notice(loopback_url: str) -> str:
    """Return the ``notice`` text telling a VS Code extension user to use the web app."""
    return json.dumps({
        "type": "notice",
        "text": (
            f"VS Code is no longer supported by {PRODUCT_NAME}. "
            f"Use the web app instead: {loopback_url}"
        ),
    })

_NO_PASSWORD_LOG = (
    "Refusing non-localhost auth handshake from %s: no remote password is set"
)
_NO_PASSWORD_REFUSAL: dict[str, Any] = {
    "type": "error",
    "code": "localhost_only",
    "text": "Remote access is turned off: no remote password is set, so "
            "only this computer may connect. Set one in Settings > Remote "
            f"password on the computer running {PRODUCT_NAME} (or run "
            "install.sh there).",
}
#: The private (``local_only``) daemon's answer to any peer that is not
#: one of the machine's own clients: no password gets it in.
_LOCAL_ONLY_REFUSAL: dict[str, Any] = {
    "type": "error",
    "code": "auth_failed",
    "text": "This daemon accepts local clients only.",
}
_UNREGISTERED_KEY = (
    "this machine is not registered there: add that machine here again, or this one there"
)
_NO_ENROL_PASSWORD = (
    "no remote password is set there, so no machine can be added with one: add it over ssh "
    "(user@host) or set a remote password in its settings"
)
_WRONG_ENROL_PASSWORD = "that is not the remote password of the machine"
_UNSIGNED_HANDSHAKE = "the handshake was not signed with the key it named"
_NO_OWN_KEY = "the daemon there has no usable key for machine links: its log says why"
_LINKS_ONLY = "Only a linked machine may send this."


def _auth_locked(lock_remaining: float) -> dict[str, Any]:
    """Return the ``auth_locked`` event for a rate-limited peer.

    Args:
        lock_remaining: Seconds left on the peer's brute-force lockout.

    Returns:
        The event, with ``retry_after`` rounded up to whole seconds.
    """
    return {"type": "auth_locked", "retry_after": math.ceil(lock_remaining)}


def _sent_by_nobody(cmd: dict[str, Any], ctx: ApiContext) -> bool:
    """Whether *cmd* starts a task that no signed-in person sent.

    A ``run`` that says the scheduler is behind it: a cron job's own
    task (``cronJob``, or the unattended text of a prompt job, as
    ``task_runner`` reads them), a task that a process of a command job
    sends (``noUser``: a script's, those of a messaging channel's
    scheduled tick) and a sub-task whose parent has no user (``noUser``
    from the daemon that forwards it).  Only a program is taken at its
    word, over the machine's own connection or another daemon's: a
    page's task is its user's, whatever the page wrote.

    Args:
        cmd: The validated command.
        ctx: The transport context of the call.
    """
    if cmd["type"] != "run" or not (ctx.is_local or ctx.conn_state.get("peer")):
        return False
    return bool(cmd.get("noUser") or cmd.get("cronJob")) or cron_agent.is_unattended_text(
        str(cmd.get("prompt", "")) + str(cmd.get("appendToPrompt") or "")
    )


@dataclass(frozen=True)
class ApiContext:
    """Transport context of one in-flight server API call.

    Bundles the per-connection state a :class:`ServerApi` handler may
    need, so handler signatures stay uniform (``handler(cmd, ctx)``)
    and the API layer never depends on how the client authenticated.

    Attributes:
        endpoint: The client connection the command arrived on — a
            ``websockets`` ``ServerConnection``.  Used for direct
            replies.
        conn_state: Per-connection mutable state holding at least the
            connection's unique ``conn_id``.
        is_local: ``True`` when the connection authenticated with the
            daemon's local token from a loopback address (a local
            Python client such as a ``daemon_client`` run), ``False``
            for a remote browser client that supplied the password.
    """

    endpoint: Any
    conn_state: dict[str, Any]
    is_local: bool


class ServerBackend(Protocol):
    """Daemon capabilities the server API dispatches onto.

    Structural type of the object backing :class:`ServerApi` — in
    production the ``RemoteAccessServer`` of
    :mod:`kiss.server.web_server`, which owns the transports and the
    backend agent server.  Only the
    members the API layer actually calls are declared; see the
    implementing methods in ``web_server.py`` for full behaviour
    documentation.
    """

    _printer: Any
    _agent_server: Any
    _shutdown_initiated: bool
    port: int
    user_browser: UserBrowser

    def _lan_urls(self) -> list[str]: ...

    async def _reply_direct(
        self, endpoint: Any, reply: dict[str, Any], what: str,
    ) -> None: ...

    async def _run_cmd(self, cmd: dict[str, Any]) -> None: ...

    async def _handle_open_file(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_save_file(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_open_in_browser(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_open_with_default_app(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_stage_html_view(self, cmd: dict[str, Any]) -> None: ...

    async def _handle_share_chat(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_share_chat_tasks(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_check_paths(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_get_task_update(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_get_replay_image(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_get_task_events(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_get_task_timeline(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_list_dir(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    def _cmd_work_dir(self, cmd: dict[str, Any]) -> str: ...

    async def _handle_git_status(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_git_log(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_git_show(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_git_action(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    async def _handle_fs_action(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> None: ...

    def _handle_voice_transcribe(
        self, cmd: dict[str, Any], endpoint: Any,
    ) -> Coroutine[Any, Any, None]: ...

    def _handle_voice_stream(self, cmd: dict[str, Any], endpoint: Any) -> None: ...

    async def _handle_active_tasks_query(self, endpoint: Any, hold: object = None) -> None: ...

    def _sanitized_restored_tabs(
        self, cmd: dict[str, Any],
    ) -> list[dict[str, str]]: ...

    async def _handle_ready(
        self, cmd: dict[str, Any], websocket: Any, user: str = "",
    ) -> None: ...

    async def _handle_submit(
        self, cmd: dict[str, Any], endpoint: Any = None,
    ) -> None: ...

    async def _send_welcome_info(self, conn_id: str = "") -> None: ...

    async def _handle_run_update(self, conn_id: str = "") -> None: ...

    async def _handle_update_models(self, conn_id: str = "") -> None: ...

    async def _handle_snooze_update(self, latest: str = "") -> None: ...

    async def _handle_update_when_idle(self, cancel: bool = False) -> None: ...

    def _tunnel_status(self) -> dict[str, Any]: ...

    def _set_tunnel_mode(
        self, mode: str, token: str = "", url: str = "", password_only: bool = False,
        remote_password: str | None = None,
    ) -> dict[str, Any]: ...

    def _start_tunnel_login(self, provider: str, server: str, name: str) -> dict[str, Any]: ...

    def _cancel_tunnel_login(self) -> dict[str, Any]: ...

    def _tunnel_logout(self) -> dict[str, Any]: ...

    def _user_session(self, credential: str) -> str: ...

    def _ask_before_reset(self, conn_id: str) -> bool: ...

    async def _handle_server_reset(self, conn_id: str = "") -> None: ...

    def _client_ip(self, websocket: Any) -> str: ...

    def _peer_is_loopback(self, connection: Any) -> bool: ...

    def _machine_keys(self) -> dict[bytes, str]: ...

    def _register_link(self, websocket: Any, key: bytes) -> bool: ...

    def _admit_enrolment(self, request: object, signer: str = "") -> dict[str, Any]: ...

    def _auth_lock_remaining(self, ip: str) -> float: ...

    def _record_auth_failure(self, ip: str) -> None: ...

    @property
    def local_token(self) -> str: ...

    @property
    def local_only(self) -> bool: ...

    @property
    def _loopback_url(self) -> str: ...


class ServerApi:
    """The Sorcar server's code-level API.

    The actual code API every client command invokes.  Each catalog
    entry in :data:`API` names (via ``ApiCommand.handler``) the method
    of this class that services it, so the clients — the remote
    webapp's chat page (through ``media/api.js``) and the Python
    clients — call these methods remotely by sending
    the catalog's JSON commands.  The transport layer
    (``RemoteAccessServer._dispatch_client_command``) parses the JSON
    and hands every command to :meth:`dispatch`; it never routes a
    command itself, so this class is the single place where the wire
    API is bound to daemon behaviour.

    The heavy lifting stays in the *backend*
    (:class:`ServerBackend`); this class owns exactly the API-level
    concerns: pre-validation drops, catalog validation, per-connection
    stamping (``connId`` / ``workDir`` / tab registration), wire→
    backend field translation, and per-command routing.

    The remote webapp's non-command interactions are part of this API
    as well: a remote WSS connection must first complete the password
    handshake serviced by :meth:`authenticate` before its commands are
    dispatched, and the webapp's trajectory-viewer HTTP data endpoints
    are serviced by :meth:`trajectory_jobs` /
    :meth:`job_trajectories`.

    Attributes:
        commands: The catalog this API validates and routes by: every
            command it accepts, keyed by wire name.  :data:`API`, the
            commands of a daemon that serves one user.  A subclass that
            adds commands names its own catalog here and implements
            their handlers.
        notice_dismissals: What the "Do not show this again" box of a
            notice does, by the notification's id
            (:meth:`dismiss_notice`).
        routed: The commands of a tab that are looked at for a tab
            bound to a remote machine, which sends them there
            (:meth:`RemoteTabs.route
            <kiss.server.remote_tabs.RemoteTabs.route>`).
        forwarders: The commands a registered machine answers when
            they carry ``machine``, by what forwards each.  How the
            reply of one is produced the next four say; a command that
            none of them names, and no branch of :meth:`_dispatch_now`,
            is answered in order with its sender's later commands.
        history_writes: The forwarded commands that write the
            machine's history or its projects: every page refetches
            the merged history after one, and with it the projects of
            the machines.
        own_actions: The forwarded commands that are a user's own
            action: answered in the background, never dropped.
        polls: The forwarded commands a page repeats: one that is on
            its way is not asked again.
        ordered_actions: The forwarded commands answered in the
            background, one after another per connection and machine
            in the order sent, as the :attr:`history_writes` are.
    """

    commands: Mapping[str, ApiCommand] = API
    notice_dismissals: Mapping[str, Callable[[], None]] = {
        VSCODE_RETIRED_NOTICE_ID: dismiss_vscode_retired_notice,
    }
    routed: frozenset[str] = ROUTED_COMMANDS
    forwarders: Mapping[str, Callable[[str, dict[str, Any]], dict[str, Any] | None]] = (
        sidebar_panels.MACHINE_FORWARDERS
    )
    history_writes: frozenset[str] = frozenset({
        *sidebar_panels.MACHINE_HISTORY_WRITES, *sidebar_panels.MACHINE_PROJECT_WRITES,
        "setTaskTags",
    })
    own_actions: frozenset[str] = frozenset({
        "cronAction", "machineAction", "appAction",
        "startCodexLogin", "recordFileUsage", "recommendationClicked", "recommendationSeen",
        "shareChatTasks", "searchSkills", "installSkill", "deleteSkill",
        "searchPackages", "installPackage", "deletePackage",
    })
    polls: frozenset[str] = frozenset({
        *sidebar_panels.MACHINE_PANEL_REPLIES,
        "getModels", "getClaudeCodeStatus", "getClaudeCodeUsage", "getCodexStatus",
        "getTunnelStatus", "getMachineLoad",
    })
    ordered_actions: frozenset[str] = frozenset({"gitAction", "fsAction", "setTaskBudget"})

    def __init__(self, backend: ServerBackend) -> None:
        """Bind the API to its daemon backend.

        Args:
            backend: The daemon object providing the transports and
                command implementations (in production the
                ``RemoteAccessServer``).

        Raises:
            TypeError: When a catalog entry names a handler this
                class does not implement — catching a routing typo at
                daemon startup instead of on first use.
        """
        self._backend = backend
        self.remote_views = RemoteViews(backend)
        self.remote_tabs = RemoteTabs(backend, self.remote_views)
        # In-flight background replies (``appsStatus``, ``machines``,
        # the subpanel forwards) and detached commands
        # (``worktreeAction``): the event loop keeps only weak
        # references to tasks.
        self._background_replies: set[asyncio.Task[None]] = set()
        # Machine registry changes and work-dir round trips run as
        # background tasks (so a slow handshake never holds up the
        # connection's other commands) but, per machine, in command
        # order: the tasks start in the order the commands arrived and
        # the machine's lock (made on first use) hands itself on first
        # come, first served, so two ``setWorkDir`` for one machine
        # apply, and answer, in the order they were sent, while an
        # unreachable machine holds up no other machine's.  The names
        # come off the wire, so a lock is dropped with its last user
        # (``_machine_lock``) instead of living for the daemon's life.
        self._machine_locks: dict[str, asyncio.Lock] = {}
        self._machine_lock_users: Counter[str] = Counter()
        # The subpanel forward in flight per (connection, command,
        # machine): a poll repeated while its predecessor is still
        # waiting on the machine is dropped (see ``_spawn_panel_reply``).
        self._panel_replies: dict[tuple[str, str, str], asyncio.Task[None]] = {}
        # The latest detached command per (connection, tab) (see
        # ``_dispatch_detached``): the tab's next command from that
        # connection queues behind it.
        self._pending_routes: dict[tuple[str, str], asyncio.Task[None]] = {}
        # The turn of each ``closeTab`` being done, per (tab, ack) (see
        # ``_close_turn``); one goes with its last delivery.
        self._close_turns: weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        # The latest dictation per connection (see ``voice_transcribe``):
        # the connection's next one is answered after it.
        self._pending_voice: dict[str, asyncio.Task[None]] = {}
        # The latest history page asked for per connection (see
        # ``get_history``): the connection's next one is answered after it.
        self._pending_history: dict[str, asyncio.Task[None]] = {}
        # Per connection with history pages under way: set while the
        # page being answered waits for the registered machines' rows
        # (see ``await_own_history``).  The page's worker thread says
        # so; the entry goes with the connection's last page.
        self._history_asks_machines: dict[str, asyncio.Event] = {}
        # The latest ``@``-mention file list asked of a machine per
        # (connection, tab, machine) (see ``dispatch``): the next one
        # with the same key is answered after it.
        self._pending_files: dict[tuple[str, str, str], asyncio.Task[None]] = {}
        # The latest Git or file action forwarded to a machine per
        # (connection, machine) (see ``dispatch``): the next one with
        # the same key runs after it.
        self._pending_actions: dict[tuple[str, str], asyncio.Task[None]] = {}
        # The latest read forwarded to a machine per (connection,
        # machine, queue) (see ``dispatch``): the next one with the same
        # key is answered after it.  A queue of ``MACHINE_READ_QUEUES``,
        # or that of one list of the Skills subpanel (the skills of a
        # folder, the extensions, the plugins).
        self._pending_reads: dict[tuple[str, str, str], asyncio.Task[None]] = {}
        # The highest ``listGeneration`` asked for in a queue of a Skills
        # list while it holds a list (see ``_queue_list``).
        self._list_generations: dict[tuple[str, str, str], int] = {}
        # The latest tunneling mode picked per (connection, machine;
        # empty for this daemon; see ``set_tunnel_mode``): the next
        # one with the same key is stored after it.  A sign-out from
        # the tunnel server is one of them (``tunnel_logout``): it
        # takes back the choice a mode pick may make, so it waits for
        # the picks before it and the picks after it wait for it.
        self._pending_modes: dict[tuple[str, str], asyncio.Task[None]] = {}
        # The latest cancel of, or sign-out from, the tunnel server per
        # (connection, machine; empty for this daemon; see
        # ``start_tunnel_login``): a sign-in asked after it starts once
        # it is done, so it never cancels the sign-in that replaced the
        # one cancelled.
        self._pending_logins: dict[tuple[str, str], asyncio.Task[None]] = {}
        # The brand's running ``signin login`` (see ``signin_login``).
        self.signin = SigninLogin()
        # The ids of the notices this daemon was told to retire (see
        # ``dismiss_notice``): a ``ready`` skips them in the event-loop
        # step in which it sends its bootstrap events.
        self.dismissed_notices: set[str] = set()
        # Set by ``stop_admitting``: from then on no reply is spawned
        # and no Git Commit or Create PR is started (a frame can still
        # arrive while a shutdown waits, before the listeners close).
        self._closing = False
        for spec in self.commands.values():
            if not callable(
                getattr(self, spec.handler, None)
            ):
                raise TypeError(
                    f"API command {spec.name!r} names unknown handler "
                    f"{spec.handler!r}"
                )

    async def dispatch(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Route one client command to its API method.

        The single entry point of the code API.  Applies, in order:

        1. Canonicalises a string ``tabId`` (surrounding whitespace
           stripped) and writes it back into *cmd*, so the registry,
           the agent-state registry, the printer and the cleanup
           tail all key the tab identically.
        2. Validates *cmd* against the catalog
           (:func:`validate_command`) and answers an invalid command
           with a direct ``error`` event to the sender only, which
           tells a registered machine which of its requests it
           refuses, as every refusal below does
           (:func:`~kiss.server.commands.request_generation`).
        3. Stamps the connection's ``conn_id`` as ``connId`` —
           overwriting any client-supplied value so it cannot be
           spoofed — which keys the backend's per-connection
           autocomplete state, and drops a ``tabUser`` that no other
           daemon's stream wrote (:meth:`_tab_user`).
        4. Stamps whose command it is, ``user`` and ``isOwner``,
           whatever the client wrote there (:meth:`_stamp_sender`):
           every check below and every handler reads these two.
        5. Refuses, to the sender alone (:meth:`_turn_down`) and
           before a handler or another machine sees the command:
           a command that is not the owner's (:meth:`_guest_refusal`:
           this daemon serves one user; one that serves several lets
           a guest send what the catalog marks for guests,
           :attr:`ApiCommand.guest`); a command that names the
           tab of another user, as ``tabId`` or, in a command of a
           terminal tab (one a guest may send that requires it), as
           ``tab_id``
           (:meth:`TabRegistry.claim
           <kiss.server.tab_registry.TabRegistry.claim>`; a program on
           this machine that acts for the owner is taken at its word,
           save where it starts a sub-agent there); and a command whose
           sender may not do it to the task, chat or project it names
           (:attr:`ApiCommand.needs`, :meth:`_access_refusal`; the ids
           of a command for a registered machine are that machine's to
           check, :meth:`_names_history`).  What a need cannot say
           (what a tab shows, a task that is running, a project named
           inside ``project``) the command's handler checks
           (:mod:`kiss.server.commands`).
        6. Records the command's ``tabId`` in the connection's
           bookkeeping (:meth:`_record_tab`).
        7. Hands the command to :meth:`_route`, which does the rest.
           (A daemon that serves several users runs a guest's command
           as that guest there, with the guest's files.)
        8. Blanks a ``workDir`` naming a filesystem root (``/``,
           ``C:\\`` — see :func:`kiss.core.utils.is_root_dir`) so it is
           treated exactly like an absent one: a client whose cwd
           degenerated to the root can never make the daemon's single
           global working directory the whole disk, nor run a task
           there.  A task whose command names no ``workDir`` runs in
           the folder picked for its chat in the bottom strip (``pickWorkDir``: the
           tab's alone, it changes no default), else in its project's,
           else in that global directory (``config.json`` ``work_dir``:
           the default the Settings sheet stores with ``saveConfig``;
           ``setWorkDir`` sets it for API clients and for the strip's pick for
           a chat of another daemon whose tasks run on this machine).
        9. Sends a task command of a tab bound to a remote machine to
           that machine (:class:`~kiss.server.remote_tabs.RemoteTabs`),
           and a workspace command stamped ``machine`` (the Explorer,
           Source Control view, folder picker and file editor of such
           a tab: :data:`kiss.server.sidebar_panels.MACHINE_WORKSPACE_REPLIES`),
           a settings command stamped ``machine`` (the settings
           sheet opened for the machine:
           :data:`kiss.server.sidebar_panels.MACHINE_SETTINGS_REPLIES`)
           a subpanel command stamped ``machine`` (the Schedule,
           Skills, Connectors, Spend and Recommendations subpanels
           shown for it:
           :data:`kiss.server.sidebar_panels.MACHINE_PANEL_REPLIES`)
           or the Task Info line's ``getTaskUpdate`` stamped
           ``machine`` (the Task update of the task such a tab runs
           there:
           :func:`kiss.server.sidebar_panels.machine_task_update_reply`)
           to the machine's daemon, answering the sender with its
           reply.
        10. Invokes the :class:`ServerApi` method named by the
            command's catalog entry.

        Args:
            cmd: The parsed JSON command dictionary (the transport
                guarantees a dict).
            ctx: The transport context of this call.
        """
        tab_id = cmd.get("tabId")
        if isinstance(tab_id, str):
            # Canonicalise ONCE, before validation and every handler:
            # ``TabRegistry`` strips ids it stores and broadcasts, so
            # a handler keying ``AgentState`` / ``_tab_chat_views`` /
            # local-tab counts by the raw string gave one wire tab two
            # identities, and closing the canonical id leaked the rest.
            # Only a PRESENT field is written back: writing ``""`` for
            # an absent one made ``validate_command`` see it as present,
            # so the catalog's ``required=("tabId",)`` never fired and a
            # ``tabId``-less ``closeTab`` got no reply (conc1018 H2-F2).
            tab_id = tab_id.strip()
            cmd["tabId"] = tab_id
        else:
            tab_id = ""
        error = validate_command(cmd, self.commands)
        if error:
            reply: dict[str, Any] = {"type": "error", "text": error}
            if tab_id:
                reply["tabId"] = tab_id
            if generation := request_generation(cmd, of_link=True):
                reply["generation"] = generation
            await self._backend._reply_direct(ctx.endpoint, reply, str(cmd.get("type")))
            return
        # Whose tab the command names is the stream's to say that
        # another daemon forwards it on (``peer``, ``RemoteTab.user``):
        # what any other client wrote there is dropped, here and so in
        # what this daemon forwards to a registered machine.
        if not ctx.conn_state.get("peer"):
            cmd.pop("tabUser", None)
        cmd["connId"] = ctx.conn_state["conn_id"]
        await self._stamp_sender(cmd, ctx)
        # Who started a task is separate from whose permissions it runs
        # with.  A page (even on loopback) sends ``submit``; a program
        # uses the local token.  Preserve that distinction when a daemon
        # forwards the submit.  ``run`` is the programmatic API, except
        # for a frontend explicitly relaying a user's own input.  A
        # local child keeps its parent's cron rule; a child sent across
        # machines has no parent row on the receiving daemon.
        peer = bool(ctx.conn_state.get("peer"))
        if cmd["type"] == "submit" and not peer:
            cmd["automatic"] = ctx.is_local
        elif cmd["type"] == "run":
            cmd["automatic"] = not cmd.get("userInitiated") and (
                peer or not str_field(cmd, "parentTaskId").strip()
            )
        # Refused before the command is forwarded anywhere, the settings
        # of a registered machine included.  Updates, the server reset
        # and reboots are the owner's on every machine, a hosted one
        # (``hosted_machine``) too: no catalog entry lets a guest send them.
        refusal = self._guest_refusal(cmd, ctx)
        # Nobody names, and so steers or closes, the tab of another
        # user, and a tab that was nobody's is its sender's from then
        # on: a guest's, whose events would go to the owner's pages
        # otherwise (the tab of the sub-agent a guest's task starts),
        # and the owner's, which the run of a guest's sub-agent that
        # named it would take otherwise.  A program on this machine
        # that acts for the owner (the daemon's own tools, the owner's
        # command line) is taken at its word, save where it starts a
        # sub-agent in the tab of another user: that run is its parent
        # task's user's (:meth:`_stamp_sender`), and so is the tab it
        # runs in.  Its tab takes none of the owner's room, and is the
        # owner's whatever tabs the owner's pages show.  A command that
        # is refused anyway makes no tab its sender's: it is answered
        # in the tab it names only when that is its sender's already.
        # The commands of a terminal tab, a guest's to send as they
        # are the owner's, name their tab ``tab_id``: one tab more,
        # its sender's as well, whatever ``tabId`` they carry beside.
        named_tabs = [tab_id]
        entry = self.commands[cmd["type"]]
        if entry.guest and "tab_id" in entry.required:
            named_tabs.append(str(cmd["tab_id"]).strip())
        foreign_tab = False
        for named_tab in filter(None, named_tabs):
            registry = self._backend._agent_server.tab_registry
            tab_user = self._tab_user(cmd, ctx)
            program = ctx.is_local and cmd["isOwner"]
            if refusal:
                foreign_tab = registry.user_of(named_tab) != tab_user
            else:
                # Another daemon's link shows no tab, and lasts.
                foreign_tab = not registry.claim(
                    named_tab, tab_user, ctx.conn_state["conn_id"],
                    shows=not ctx.conn_state.get("link"), spare=program,
                )
            if program:
                sub_agent = cmd["type"] == "run" and str_field(cmd, "parentTaskId").strip()
                foreign_tab = bool(sub_agent) and registry.user_of(named_tab) != tab_user
            if foreign_tab:
                break
        if not refusal and foreign_tab:
            refusal = access.NO_ACCESS
        if not refusal and self._names_history(cmd):
            refusal = await asyncio.to_thread(self._access_refusal, cmd)
        if refusal:
            await self._turn_down(cmd, ctx, refusal, own_tab=not foreign_tab)
            return
        if tab_id:
            self._record_tab(tab_id, ctx)
        await self._route(cmd, tab_id, ctx)

    async def _stamp_sender(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Stamp *cmd* with whose it is (``user``, ``isOwner``), whatever the client wrote there.

        ``user`` is the user of the connection.  Another daemon's
        connection (``peer``: every one that a machine's key admitted,
        whatever it said it is for) forwards the commands of its own
        users, each stamped by that daemon with a ``user`` field: the
        user's address, or ``""`` for a user that daemon has no
        address for (it is signed in nowhere, or its scheduler started
        the task).  Nobody's (``""``) when the scheduler, not a
        person, started the task, and when another daemon forwards a
        command that is not the owner's here for a user it names no
        address for.

        A command without the field that comes over a connection a
        machine's key admitted is that daemon's own, and nobody's
        here: it has neither the owner's rights nor a user's, and
        names the tab of nobody (what it says of ``tabUser`` is
        dropped).  It is carried out only when it is a daemon's own
        business (:attr:`ApiCommand.daemon`: a ``ping``, the cards
        of the machines it introduces, the end of its link, what it
        says of a call) and names no tab; it is then marked
        ``daemonsOwn``, which nobody else writes.  Every other one is
        refused as the command of somebody this machine does not let
        in is (:meth:`_guest_refusal`): a daemon names the user of
        whatever it sends for one, the upkeep of its streams
        included.

        ``isOwner`` says whether the command is the owner's of this
        machine.  A command that another daemon forwards for a user:
        when that user is the owner here (:meth:`_names_owner`).  That
        daemon's own: never.  Every other command of a daemon that
        serves one user: always.

        Only a program on this machine and another daemon, which
        dispatch sub-agents, are believed about a parent task
        (``parentTaskId``, ``parentTabId``).  A page never names one:
        what a page wrote there is dropped.

        ``userEpoch`` is the server's to write and nobody else's: what
        a client wrote there is dropped.  A server that tells one stay
        of a user from the next stamps it; the daemon of one user
        stamps none.

        Args:
            cmd: The validated command.
            ctx: The transport context of the call.
        """
        state = ctx.conn_state
        peer = bool(state.get("peer"))
        cmd.pop("userEpoch", None)
        cmd.pop("daemonsOwn", None)
        nobodys = bool(state.get("machineKey")) and "user" not in cmd
        cmd["localClient"] = ctx.is_local
        cmd["authKind"] = str(state.get("authKind") or "")
        cmd["baseWorkDir"] = str(state.get("baseWorkDir") or "")
        if state.get("authKind") == "loopback":
            # A token-less loopback client never names a script file to execute.
            cmd.pop("seaPath", None)
        if nobodys:
            cmd.pop("tabUser", None)
            if self.commands[cmd["type"]].daemon and not cmd.get("tabId"):
                cmd["daemonsOwn"] = True
        forwarded = peer and "user" in cmd
        stamped = str_field(cmd, "user").strip().lower() if peer else ""
        cmd["isOwner"] = not nobodys and (not forwarded or self._names_owner(stamped, cmd))
        owner_address = str(state.get("user", ""))
        if cmd["isOwner"] and _sent_by_nobody(cmd, ctx):
            cmd["user"] = ""
        elif stamped and (
            not cmd["isOwner"]
            or bool(state.get("machineKey"))
            or stamped == owner_address
            or stamped == users.owner_now()
        ):
            cmd["user"] = stamped
        else:
            # Owner status without a matching owner address (e.g. a peer's
            # arbitrary forwarded name when this daemon is signed in
            # nowhere) keeps the connection's own user, never a forged name.
            cmd["user"] = owner_address if cmd["isOwner"] else ""
        if not (cmd["isOwner"] and (ctx.is_local or peer)):
            cmd.pop("parentTaskId", None)
            cmd.pop("parentTabId", None)

    def _names_owner(self, stamped: str, cmd: dict[str, Any]) -> bool:
        """Whether *cmd*, which another daemon forwards for the user *stamped*, is the owner's here.

        A machine that is signed in is its account's: the command is
        the owner's when that daemon names the address of this
        machine's owner, and no other.  Not one it names no address
        for: the owner of a daemon that is signed in nowhere, or was
        signed out since this machine was registered with it, is not
        known here, and that daemon's scheduler works for its owner.

        A machine that is signed in nowhere has no address to compare
        with and no account of its own: it serves the owner of a
        daemon that has it registered as its own owner.  So the
        command is the owner's unless that daemon says it is not its
        own owner's (``isOwner``, as that daemon stamped it: read
        before this daemon's stamp replaces it) or names the tab of
        one of its guests (``tabUser``).  Costs three ``stat``
        (:func:`users.owner_now <kiss.server.users.owner_now>`).

        Args:
            stamped: The address, lower-cased; ``""`` when that daemon
                names none.
            cmd: The validated command, as that daemon sent it.
        """
        owner = users.owner_now()
        if owner:
            return stamped == owner
        return cmd.get("isOwner") is not False and not str_field(cmd, "tabUser")

    def _guest_refusal(self, cmd: dict[str, Any], ctx: ApiContext) -> str:
        """Return why the sender of *cmd* may send nothing here; ``""`` for the owner's.

        This daemon serves one user: a command that is not the owner's
        (another daemon forwards it for somebody else,
        :meth:`_names_owner`, or sends it for nobody) is refused,
        whatever it asks for.  Not another daemon's own business with
        this one (``daemonsOwn``, :meth:`_stamp_sender`): that is no
        user's, and is answered with nothing of the owner's.

        Args:
            cmd: The validated, stamped command.
            ctx: The transport context of the call.
        """
        return "" if cmd["isOwner"] or cmd.get("daemonsOwn") else users.OWNER_ONLY

    @staticmethod
    def _tab_user(cmd: dict[str, Any], ctx: ApiContext) -> str:
        """Return the user whose chat tabs the connection of *cmd* makes and names.

        A chat tab is the user's whose connection made it: a guest's
        when a session token admitted the connection, else the owner's
        (``""``).  Another daemon's stream (``peer``) forwards the
        commands of that daemon's users, each of a guest's tab stamped
        with the guest (``tabUser``, see
        :class:`~kiss.server.remote_tabs.RemoteTab`): the tab is that
        guest's of the other daemon
        (:func:`~kiss.server.tab_registry.peer_user`), so that the
        owner and every guest of that daemon have a tab each on one
        chat of this machine.  Only such a connection is taken at its
        word: a page's tab is its connection's user's, whatever the
        page wrote.  A program on this machine that acts for a guest
        (:meth:`_stamp_sender`) makes and names that guest's tabs.

        A command of that stream which is not the owner's here names
        the tabs of the user it is stamped with, and no tab at all
        when that daemon gives no address for its user
        (:data:`~kiss.server.tab_registry.NO_USER`): never the owner's,
        whose tab a refusal would else be sent to.

        Args:
            cmd: The validated, stamped command.
            ctx: The transport context of the call.
        """
        if ctx.conn_state.get("peer"):
            address = users.normalized_email(cmd.get("tabUser"))
            if address or cmd["isOwner"]:
                return peer_user(address)
            return peer_user(users.normalized_email(cmd["user"])) or NO_USER
        if ctx.is_local and not cmd["isOwner"]:
            return str(cmd["user"])
        return str(ctx.conn_state.get("tabUser", ""))

    def _names_history(self, cmd: dict[str, Any]) -> bool:
        """Whether *cmd* names a task, a chat or a project of this machine that is to be checked.

        The ids of a command that goes to a registered machine are that
        machine's: its daemon checks them.

        Args:
            cmd: The validated, stamped command.
        """
        name = cmd["type"]
        if cmd.get("machine") and (name in self.forwarders or name in self.routed):
            return False
        return any(
            cmd.get(need.field) not in (None, "") for need in self.commands[name].needs
        )

    def _goes_to_machine(self, cmd: dict[str, Any]) -> bool:
        """Whether *cmd* is answered by the registered machine it names, never by this daemon.

        The folder such a command names (``workDir``) is a folder of
        that machine.  Only a command that cannot come back to this
        daemon counts: one of :attr:`forwarders` stamped ``machine``
        (:meth:`_dispatch_in_turn` sends it there, or answers that no
        machine has that name) and the ``terminalOpen`` of a shell
        there (:meth:`RemoteViews.route`).  A task command follows its
        tab's binding and may be this daemon's to run.

        Args:
            cmd: The validated, stamped command.
        """
        name = cmd["type"]
        return bool(cmd.get("machine")) and (name in self.forwarders or name == "terminalOpen")

    def _access_refusal(self, cmd: dict[str, Any]) -> str:
        """Return why the sender of *cmd* may not do it to what it names; ``""`` when they may.

        Checks the command's :attr:`ApiCommand.needs` with the rules of
        :mod:`kiss.server.access`.  A field that lists ids keeps the
        ones the sender may use and refuses nothing.  Blocking (reads
        the history): runs on a worker thread.

        Args:
            cmd: The validated, stamped command; a list field is
                replaced by the ids kept.

        Returns:
            ``""``, or the text of :func:`access.refusal
            <kiss.server.access.refusal>` for the first need not met.
        """
        viewer = access.viewer_of(cmd)
        for need in self.commands[cmd["type"]].needs:
            named = cmd.get(need.field)
            if isinstance(named, list):
                cmd[need.field] = [
                    one for one in named
                    if access.allows(mode_of(viewer, need.kind, one), need.mode)
                ]
            elif named not in (None, ""):
                refusal = access.refusal(mode_of(viewer, need.kind, named), need.mode)
                if refusal:
                    return refusal
        return ""

    async def _turn_down(
        self, cmd: dict[str, Any], ctx: ApiContext, text: str, own_tab: bool = True,
    ) -> None:
        """Tell the sender of *cmd*, and nobody else, that it is refused for the reason *text*.

        A refused prompt goes back to its composer, and its tab's
        running state, which the page raised when it sent the prompt,
        is lowered (``_CommandsMixin._refuse_message``).  A sidebar
        subpanel's command is answered with that panel's reply, empty
        and carrying the reason (:func:`sidebar_panels.refused_panel_reply
        <kiss.server.sidebar_panels.refused_panel_reply>`): a page asks
        for every panel when it loads, and a guest's is not to open on
        one error for each panel that is the owner's.  A refused change
        of a task's budget (``setTaskBudget``) is answered with the
        ``taskBudget`` its Task Info row waits for.  A refused request
        of KISS Office's AI bridge (``officeAi``) is answered with the
        ``officeAiReply`` the office's frame reads
        (:func:`office_ai.refused <kiss.server.office_ai.refused>`):
        an ``error`` event never reaches that frame, which then says
        that no model is connected, or waits out its request.  A registered
        machine is told which of its requests the answer refuses,
        whatever the answer is
        (:func:`~kiss.server.commands.request_generation`): its link
        takes a ``machines`` reply by that number alone, and waited
        for a refused one until the machine counted as one that does
        not answer.

        Args:
            cmd: The validated, stamped command.
            ctx: The transport context of the call.
            text: The reason, as the sender reads it.
            own_tab: Whether the tab the command names is its sender's.
        """
        if cmd["type"] in PROMPT_COMMANDS:
            tab_id = str_field(cmd, "tabId")
            if own_tab and tab_id:
                # The refusal is sent to the tab: to this connection
                # too, which may name the tab for the first time.
                self._record_tab(tab_id, ctx)
            await asyncio.to_thread(
                self._backend._agent_server._refuse_message, cmd, text, own_tab,
            )
            return
        if cmd["type"] in sidebar_panels.MACHINE_PANEL_REPLIES:
            reply = sidebar_panels.refused_panel_reply(cmd, text)
        elif cmd["type"] == "setTaskBudget":
            reply = task_budget_event(cmd, None, text)
        elif cmd["type"] == "officeAi":
            reply = office_ai.refused(cmd, text) or refusal_event(cmd, text)
        else:
            reply = refusal_event(cmd, text)
        if generation := request_generation(cmd, of_link=True):
            reply["generation"] = generation
        await self._backend._reply_direct(ctx.endpoint, reply, cmd["type"])

    async def _route(self, cmd: dict[str, Any], tab_id: str, ctx: ApiContext) -> None:
        """Have the admitted *cmd* done: here, in the background or on another machine.

        Args:
            cmd: The command, validated, stamped and let through by :meth:`dispatch`.
            tab_id: The command's canonical tab id (``""`` for none).
            ctx: The transport context of the current call.
        """
        self._settle_lazy(cmd)
        raw_wd = cmd.get("workDir")
        if isinstance(raw_wd, str) and is_root_dir(raw_wd):
            # A filesystem root is never a real workspace: it arrives
            # only from a client that inherited the root as its cwd or
            # from a tab whose persisted registry entry was poisoned by
            # one.
            # Blank it HERE — the one chokepoint every transport
            # shares — so a root can neither become the global working
            # directory via ``setWorkDir`` nor root a task or the
            # @-mention file scan at the whole disk.  The command is
            # then one that names no folder.
            cmd["workDir"] = ""
        if (
            not ctx.is_local
            and ctx.conn_state.get("authKind") == "loopback"
            and cmd.get("type") not in ("setWorkDir", "saveConfig")
            and not self._goes_to_machine(cmd)
            and isinstance(raw_wd, str)
            and Path(raw_wd).is_absolute()
        ):
            # A token-less loopback client may only name folders inside the
            # workspace it was admitted to (or its own tab's worktree).
            # ``setWorkDir``/``saveConfig`` are refused by _work_dir_pick_allowed
            # instead of silently re-rooting the global working directory.
            # The folder of a command that a registered machine answers is
            # that machine's: this daemon's workspace says nothing about it.
            base = str(ctx.conn_state.get("baseWorkDir") or "")
            if base:
                roots = [Path(base).resolve()]
                wt = self._backend._printer.worktree_dir_for_tab(str(cmd.get("tabId") or ""))
                if wt:
                    roots.append(Path(str(wt)).resolve())
                if not any(Path(raw_wd).resolve().is_relative_to(r) for r in roots):
                    cmd = {**cmd, "workDir": base}
        if self._dispatch_detached(cmd, tab_id, ctx):
            return
        await self._dispatch_now(cmd, ctx)

    async def _dispatch_now(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Route, forward or handle the validated, stamped *cmd* (the body of :meth:`dispatch`).

        Args:
            cmd: The command, validated and stamped by :meth:`dispatch`.
            ctx: The transport context of the current call.
        """
        async with self._close_turn(cmd):
            await self._dispatch_in_turn(cmd, ctx)

    def _close_turn(self, cmd: dict[str, Any]) -> AbstractAsyncContextManager[Any]:
        """Return what *cmd* is done under: the turn of its ``closeTab``, else nothing.

        A page sends a ``closeTab`` again, with the same ``ack`` and on
        its new connection, when the first was not answered, and the
        commands of two connections are dispatched side by side.  The
        close is decided once, by the registry and with the removal of
        the tab (:meth:`TabRegistry.close_tab_once`), but what it does
        before that (it ends the tab's binding to a machine,
        :meth:`RemoteTabs.route`, and marks the tab's state closed,
        ``AgentServer._close_tab``) asked whether the close was decided
        and then acted: a second delivery that asked while the first
        was between those steps and its decision ended a binding
        another surface had made meanwhile, and marked the state of a
        tab opened again.  So the deliveries of one close take turns:
        the second starts once the first has decided, and does nothing.
        One that failed before it decided leaves the close to the next.
        """
        ack = cmd.get("ack")
        if cmd["type"] != "closeTab" or not isinstance(ack, str) or not ack:
            return contextlib.nullcontext()
        key = (str(cmd.get("tabId") or ""), ack)
        return self._close_turns.setdefault(key, asyncio.Lock())

    async def _dispatch_in_turn(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Do what :meth:`_dispatch_now` does, in the command's turn (:meth:`_close_turn`)."""
        name = cmd["type"]
        # A tab bound to a remote machine (bottom strip drop-down) sends
        # its task commands there; see ``kiss.server.remote_tabs``.
        if name in self.routed and await asyncio.to_thread(self.remote_tabs.route, cmd):
            return
        # The Terminal and Browser buttons of such a tab open a shell,
        # or a page, on the machine; see ``kiss.server.remote_views``.
        if name in VIEW_COMMANDS and await asyncio.to_thread(
            self.remote_views.route, cmd,
        ):
            return
        # The Explorer, Source Control view, folder picker and file
        # editor of such a tab browse the machine's working directory,
        # the settings sheet opened for the machine shows and saves
        # its config, API keys and custom models, the model picker
        # lists and sets its models, and the Schedule, Skills,
        # Connectors, Spend and Recommendations subpanels show
        # the machine the bottom strip has picked, and the task-info
        # panel's task progress, Tags row and Max budget row are about
        # the task the tab runs there: a workspace, settings, model,
        # subpanel, task-update, task-tags or task-budget command
        # stamped ``machine`` is answered by that machine's daemon.  The
        # subpanels poll, and a machine's app probe takes
        # seconds, as does its Codex device login: their replies are
        # produced in the background (and travel on link lanes of
        # their own, see
        # :func:`~kiss.server.sidebar_panels.machine_panel_reply`,
        # :func:`~kiss.server.sidebar_panels.machine_task_update_reply`
        # and :func:`~kiss.server.sidebar_panels.machine_settings_reply`)
        # so a ``submit`` or ``stop`` sent right after them is not held
        # up behind them, on this connection or on the machine's link.
        machine = str(cmd.get("machine") or "")
        forwarder = self.forwarders.get(name) if machine else None
        if forwarder is not None:
            if name == "selectModel":
                # The model picked for the machine is the tab's on every
                # page: this daemon's tab registry keeps it
                # (``_cmd_select_model``).  The machine's daemon, sent
                # the command below, counts the pick.
                await self._backend._run_cmd(cmd)
            forwarded = self._forwarded_reply(
                ctx.endpoint, forwarder, machine, cmd,
                refetch_history=name in self.history_writes,
            )
            if name == "getTaskUpdate" and "visible" in cmd:
                # The page's word that a task's chat is on its screen or
                # has left it (the first is said once a minute, the
                # second once): never dropped, in the background, and
                # one after another per connection, machine and tab in
                # the order said, so a late "on screen" never outlives
                # the "left" said after it.
                key = (cmd["connId"], machine, f"taskVisible:{cmd.get('tabId', '')}")
                self._spawn_after(self._pending_reads, key, forwarded)
            elif name == "cancelTunnelLogin":
                # In the background, one after another per connection
                # and machine, and ahead of the sign-in asked next
                # (``start_tunnel_login``).
                self._spawn_after(self._pending_logins, (cmd["connId"], machine), forwarded)
            elif name == "tunnelLogout":
                # As a cancel, and in its turn among the tunneling modes
                # picked for the machine too, as on this daemon
                # (``tunnel_logout``): sent ahead of a pick made before
                # it, the machine would take that pick up last.
                self._spawn_after(
                    self._pending_logins, (cmd["connId"], machine), forwarded,
                    also=self._pending_modes,
                )
            elif name == "startTunnelLogin":
                self._spawn_behind(self._pending_logins, (cmd["connId"], machine), forwarded)
            elif name in self.own_actions or (name == "getTaskUpdate" and cmd.get("refresh")):
                # A user's own action (the Task update's refresh button
                # and the share button's history fetch included), never
                # dropped; slow (the device login's CLI may take a
                # minute to print its code, the share's reply may be
                # megabytes of transcripts, the check of a skill, an
                # extension or a plugin takes a model call) but in the
                # background, so it holds up none of the sender's later
                # commands.
                self._spawn_reply(forwarded)
            elif name == "setTunnelMode":
                # A tunneling mode picked in the machine's settings
                # sheet: in the background too, and one after another
                # per connection and machine in the order picked, as
                # on this daemon (``set_tunnel_mode``).
                self._spawn_after(self._pending_modes, (cmd["connId"], machine), forwarded)
            elif name == "getTaskUpdate":
                # The Task update's 5 s poll, deduplicated per tab: a
                # switch to another tab running on the same machine
                # polls at once, while the left tab's pending poll
                # (its reply outdated by the panel's token) is the one
                # not repeated.
                key = (cmd["connId"], f"{name}:{cmd.get('tabId', '')}", machine)
                self._spawn_panel_reply(key, forwarded)
            elif name == "getFiles":
                # Asked at every keystroke of a mention, and answered
                # only once the machine has indexed the folder: in the
                # background, so a ``submit`` sent meanwhile is not
                # held up, and in the order asked per tab and machine,
                # so an outdated list never lands after the current
                # one while a slow scan holds up no other tab's list.
                # Of the keystrokes typed while one list is on its way
                # only the last is asked next: the page shows no list
                # but the one for the mention on screen.
                key = (cmd["connId"], str(cmd.get("tabId") or ""), machine)
                self._spawn_after(self._pending_files, key, forwarded, newest_only=True)
            elif name in ("getSkills", "getPackages"):
                # A list of the Skills subpanel, in a queue per folder
                # (the skills) or kind (the extensions, the plugins):
                # the list asked when the tab's folder changes is not
                # the repeat of the one on its way for the folder left,
                # and the one asked after an install or a delete (the
                # list that follows an installed skill too,
                # ``_forwarded_reply``) is answered after the one on its
                # way, with what the machine has by then, instead of
                # being dropped as its repeat.  Of the lists waiting
                # together only the last is asked.
                key = (
                    self._skills_queue(cmd, machine) if name == "getSkills"
                    else (cmd["connId"], machine, f"{name}:{cmd.get('kind') or ''}")
                )
                # Made with the listGeneration the queue carries
                # (``_spawn_list``), not *cmd*'s own.
                forwarded.close()
                self._spawn_list(key, cmd, functools.partial(
                    self._forwarded_reply, ctx.endpoint, forwarder, machine,
                ))
            elif name in self.polls:
                # A poll, the model picker's list asked anew at every
                # switch to the machine, its tooltip's read of the Claude
                # plan's usage, the settings sheet's CLI
                # status probe (up to the machine's 20 s / 30 s CLI
                # bound; the Codex login polls it every 5 s), its
                # tunnel status (polled every 2 s while a tunnel
                # starts) or the Machines pane's read of the machine's
                # load (every 3 s while its row is unfolded): a repeat
                # while one is on its way is not asked again.  A poll
                # that asks for a fresh reading (``refresh``: the
                # Connectors subpanel's refresh button) is no repeat of
                # one the machine may answer from its cache, only of
                # another such.
                kind = f"{name}:refresh" if cmd.get("refresh") else name
                self._spawn_panel_reply((cmd["connId"], kind, machine), forwarded)
            elif name in self.ordered_actions or name in self.history_writes:
                # A Source Control or Explorer action, waited for up to
                # MACHINE_COMMIT_TIMEOUT (the machine may wait minutes
                # for the repository's lock, or copy a whole folder),
                # a new budget for a task running on the machine,
                # or a write of the CHATS panel or of the Task Info
                # panel's Tags row to the machine's history.db (every
                # page then refetches the merged history, see
                # ``refetch_history``): in the background,
                # so none of the sender's later commands (a stop, a
                # submit, a tab switch) is held up behind it, and one
                # after another per connection and machine in the order
                # sent, as inline: a paste then a delete apply in that
                # order.
                self._spawn_after(self._pending_actions, (cmd["connId"], machine), forwarded)
            elif name in sidebar_panels.MACHINE_READ_QUEUES:
                # A read of the machine's workspace or transcript, a
                # round trip each, and opening a machine's chat sends
                # dozens: in the background, so none of the sender's
                # later commands (the chat's earlier tasks first) is
                # held up behind them, and one after another per
                # connection, machine and queue in the order asked.
                key = (cmd["connId"], machine, sidebar_panels.MACHINE_READ_QUEUES[name])
                self._spawn_after(self._pending_reads, key, forwarded)
            else:
                # A settings command, a model pick or a file save
                # (REQUEST_TIMEOUT at most): in order with the sender's
                # later commands, so two quick picks land in the order
                # made.  A model list asked right after a pick may not
                # count it yet: the list is a poll on a link lane of
                # its own (above), which the machine answers on another
                # connection than the one the pick came in on.
                await forwarded
            return
        await getattr(self, self.commands[name].handler)(cmd, ctx)
        if name == "ready":
            # The client has the tabs now: replay the one it shows among
            # those running on remote machines to it, offer the others.
            # The tabs of the user the ``ready`` was handled for.
            await asyncio.to_thread(
                self.remote_tabs.replay_to, cmd["connId"], str(cmd.get("tabId") or ""),
                cmd.get("lazy") is True, self._tab_user(cmd, ctx),
            )
            await asyncio.to_thread(self.remote_views.replay_to, cmd["connId"])

    def _spawn_reply(self, reply: Coroutine[Any, Any, None]) -> asyncio.Task[None] | None:
        """Run *reply* as a background task that outlives the command that asked for it.

        For replies that take seconds (app probes, machine pings): each
        connection's commands are dispatched one at a time, so producing
        them inline would hold up a ``submit`` or ``stop`` sent right after
        the poll.  :meth:`cancel_background_replies` ends them at shutdown,
        after which *reply* is closed unrun instead.

        Args:
            reply: The coroutine that sends the direct reply.

        Returns:
            The task, or ``None`` once the server is shutting down.
        """
        if self._closing:
            reply.close()
            return None
        task = asyncio.create_task(reply)
        self._background_replies.add(task)
        task.add_done_callback(self._background_replies.discard)
        return task

    def _spawn_after(
        self, pending: dict[K, asyncio.Task[None]], key: K, reply: Coroutine[Any, Any, None],
        newest_only: bool = False, also: dict[K, asyncio.Task[None]] | None = None,
    ) -> asyncio.Task[None] | None:
        """Run *reply* in the background once the task *pending* holds under *key* is done.

        The replies sharing a key go out in the order they were asked
        for, as they would have inline, while other keys are answered
        meanwhile.  *pending* keeps the latest task per key, so the
        next reply with the key queues behind this one; a finished
        task leaves it.  Nothing is spawned once the server is
        shutting down (*reply* is closed unrun, as by
        :meth:`_spawn_reply`).

        Args:
            pending: The latest task per key.
            key: The key *reply* queues under.
            reply: The coroutine that sends the reply.
            newest_only: Close *reply* unrun instead when, by the time
                its predecessor is done, a newer reply queued under
                *key*: of the replies waiting together only the last
                is sent.
            also: A second queue *reply* takes its turn in, under the
                same key: it waits for the latest task of both, and
                the next reply of either waits for it.

        Returns:
            The task *reply* runs in, None when nothing was spawned.
        """
        task = self._spawn_behind(pending, key, reply, pending if newest_only else None, also)
        if task is not None:
            for queue in (pending, also):
                if queue is not None:
                    queue[key] = task
                    task.add_done_callback(functools.partial(self._forget_pending, queue, key))
        return task

    def _spawn_behind(
        self, pending: dict[K, asyncio.Task[None]], key: K, reply: Coroutine[Any, Any, None],
        superseding: dict[K, asyncio.Task[None]] | None = None,
        also: dict[K, asyncio.Task[None]] | None = None,
    ) -> asyncio.Task[None] | None:
        """Run *reply* in the background once the task *pending* holds under *key* is done.

        Unlike :meth:`_spawn_after`, *reply* does not queue under
        *key*: a later reply with the key does not wait for it (a
        cancel of a sign-in is not held up behind a slow start).
        Nothing is spawned once the server is shutting down (*reply*
        is closed unrun, as by :meth:`_spawn_reply`).

        Args:
            pending: The latest task per key.
            key: The key whose task *reply* waits for.
            reply: The coroutine that sends the reply.
            superseding: See :meth:`_after`.
            also: A second queue whose task under *key* *reply* waits
                for as well.

        Returns:
            The task, or ``None`` once the server is shutting down.
        """
        if self._closing:
            reply.close()
            return None
        previous = {queue[key] for queue in (pending, also) if queue is not None and key in queue}
        task = self._spawn_reply(self._after(previous, reply, superseding, key))
        assert task is not None
        # Cancelled before *reply* started (at shutdown: before its
        # first step, or while still waiting on its predecessor), the
        # task leaves *reply* unawaited; close it rather than let the
        # GC warn.  A reply that did run is closed already: a no-op.
        task.add_done_callback(functools.partial(self._close_reply, reply))
        return task

    @staticmethod
    def _skills_queue(cmd: dict[str, Any], machine: str) -> tuple[str, str, str]:
        """Return the key of :attr:`_pending_reads` the skills list of *cmd*'s folder queues under.

        The ``getSkills`` of a connection and the list that follows an
        installed skill share it, so an older list never lands after
        the fresh one.

        Args:
            cmd: The ``getSkills`` or ``installSkill`` command
                (``connId``, optional ``workDir``).
            machine: The registered machine it names; ``""`` for this
                daemon.
        """
        return (cmd["connId"], machine, f"getSkills:{cmd.get('workDir') or ''}")

    @staticmethod
    async def _after(
        previous: set[asyncio.Task[None]], reply: Coroutine[Any, Any, None],
        superseding: dict[K, asyncio.Task[None]] | None, key: K,
    ) -> None:
        """Await *reply* once every task of *previous* is done, however it ended.

        *reply* is skipped (``_close_reply`` closes it) when
        *superseding* is given and holds a newer task than this one
        under *key* by then.
        """
        if previous:
            await asyncio.wait(previous)
        if superseding is not None and superseding.get(key) is not asyncio.current_task():
            return
        await reply

    @staticmethod
    def _close_reply(reply: Coroutine[Any, Any, None], task: asyncio.Task[None]) -> None:
        """Close *reply* once *task*, the ``_after`` that was to await it, is done."""
        reply.close()

    @staticmethod
    def _forget_pending(
        pending: dict[K, asyncio.Task[None]], key: K, task: asyncio.Task[None],
    ) -> None:
        """Drop *task* from *pending* when it is still the latest under *key*."""
        if pending.get(key) is task:
            del pending[key]

    async def await_history_reply(self, conn_id: str) -> None:
        """Wait, briefly, for the CHATS page *conn_id* asked for to be answered.

        The desktop page asks for its CHATS rows (``getHistory``,
        answered in the background by :meth:`get_history`) right
        before its ``ready``, whose handler then queues the shown tab's
        transcript, megabytes that a slow link carries for a minute.
        The transcript is queued only once the page's reply is
        (:meth:`RemoteAccessServer._handle_ready` calls this before
        the replays), so the rows are on the wire first whatever sits
        between the daemon and the browser, and the transcript
        streams in under them.  The wait is bounded by
        :data:`HISTORY_FIRST_WAIT`, past the fan-out's own bound
        (:data:`~kiss.agents.sorcar.machines.HISTORY_FANOUT_WAIT`),
        and a connection with no page under way (the phone's drawer
        is closed) does not wait.

        Args:
            conn_id: The connection whose ``ready`` is being handled.
        """
        pending = self._pending_history.get(conn_id)
        if pending is not None:
            await asyncio.wait({pending}, timeout=HISTORY_FIRST_WAIT)

    async def await_own_history(self, conn_id: str) -> None:
        """Wait, briefly, for this daemon's own rows of the CHATS page *conn_id* asked for.

        The page handles the frames of a (re)connect in the order they
        arrive, each on its main thread: with the replies of ``ready``
        (the model list, the settings, a dozen more) in front of it,
        the CHATS list was the last thing to appear.
        :meth:`RemoteAccessServer._handle_ready` calls this before its
        first reply, so the list goes out first.  The wait is for what
        this daemon has at hand only: it ends when the connection's
        pages are answered, when the one being answered starts to
        wait for the registered machines' rows
        (:meth:`_history_fanout_started`; their answer takes a network
        round trip, or
        :data:`~kiss.agents.sorcar.machines.HISTORY_FANOUT_WAIT` when
        one is down), or after :data:`HISTORY_AHEAD_WAIT`.  A
        connection with no page under way does not wait.

        Args:
            conn_id: The connection whose ``ready`` is being handled.
        """
        pending = self._pending_history.get(conn_id)
        if pending is None:
            return
        asked = asyncio.ensure_future(self._history_asks_machines[conn_id].wait())
        try:
            await asyncio.wait(
                {pending, asked}, timeout=HISTORY_AHEAD_WAIT,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            asked.cancel()

    def _note_history_fanout(self, conn_id: str) -> None:
        """Let a ``ready`` of *conn_id* that waits for the page's own rows go on.

        The page that says so is the one being answered: its thread
        posts this before it returns.  Only a page cancelled meanwhile
        (at shutdown) has nothing kept for it any more.
        """
        asks = self._history_asks_machines.get(conn_id)
        if asks is not None:
            asks.set()

    def _history_fanout_started(self, conn_id: str) -> None:
        """Note that the CHATS page of *conn_id* has its own rows and now asks the machines.

        Called by :meth:`AgentServer._get_history
        <kiss.server.server.AgentServer._get_history>` on the page's
        worker thread; the note is taken on the event loop.

        Args:
            conn_id: The connection the page is for.
        """
        with contextlib.suppress(RuntimeError):  # the loop closed meanwhile
            self._backend._printer._loop.call_soon_threadsafe(self._note_history_fanout, conn_id)

    async def _history_page(self, cmd: dict[str, Any], asks: asyncio.Event) -> None:
        """Answer one CHATS page (:meth:`get_history`).

        Args:
            cmd: The ``getHistory`` command.
            asks: Its connection's word that the page being answered
                waits for the machines' rows; taken back once this
                page is answered, for the pages behind it.
        """
        try:
            await self._forward_detached(cmd)
        finally:
            asks.clear()

    def _forget_history_asks(self, conn_id: str, page: asyncio.Task[None]) -> None:
        """Drop what is kept for *conn_id* once *page*, the last of its CHATS pages, is done."""
        if conn_id not in self._pending_history:
            self._history_asks_machines.pop(conn_id, None)

    def _dispatch_detached(self, cmd: dict[str, Any], tab_id: str, ctx: ApiContext) -> bool:
        """Dispatch *cmd* in the background when its tab binds to a machine or waits on one.

        A ``submit``, ``run`` or ``resumeSession`` naming a ``machine``
        connects to it first (:meth:`RemoteTabs.route` blocks for up
        to the link's timeout when the host is black-holed), and
        the connection's commands are dispatched one after another:
        routed inline, the bind would hold up every other tab of the
        surface and the ``closeTab`` that would stand the bind down.
        So the bind runs as a background task, and every later command
        the connection sends for the tab (a ``stop``, a ``closeTab`` or
        an ``openTab`` sent while it still connects) queues behind it
        in its order, as it would have been dispatched inline: a
        ``stop`` reaches the machine after the run it refers to, a
        ``closeTab`` unbinds the tab the bind registered and closes it
        on the machine too, and an ``openTab`` after that ``closeTab``
        reopens the tab instead of being undone by the close.  Only
        that tab of that connection waits: the surface's other tabs
        are answered meanwhile, and so is another surface showing the
        same tab, whose commands never waited for this connection's
        (the registry orders the two, see :mod:`kiss.server.remote_tabs`).

        The machine's view stream is kept open for the bind from here,
        before the connection's next command is taken
        (:meth:`RemoteViews.expect`): a page that switches to another
        chat of the machine sends the ``closeTab`` of the chat it left
        right after the bind, and that close must not take the stream
        the bind is about to use.

        Args:
            cmd: The validated, stamped command.
            tab_id: The command's canonical tab id as :meth:`dispatch`
                computed it: ``""`` when absent or not a string (a
                ``ready`` carries whatever the page sent and names no
                tab to queue under).
            ctx: The transport context of the current call.

        Returns:
            ``True`` when *cmd* is handled in the background, ``False``
            when the caller dispatches it inline.
        """
        key = (cmd["connId"], tab_id)
        binds = cmd["type"] in ("submit", "run", "resumeSession") and cmd.get("machine")
        if not tab_id or not (binds or key in self._pending_routes):
            return False
        if binds:
            self.remote_views.expect(str(cmd["machine"]))
        self._spawn_after(
            self._pending_routes, key, self._dispatch_logged(cmd, ctx, tab_id if binds else ""),
        )
        return True

    async def _dispatch_logged(
        self, cmd: dict[str, Any], ctx: ApiContext, binds_tab: str = "",
    ) -> None:
        """Dispatch *cmd* now, logging a failure instead of dying silently in a background task.

        The bind of a command that binds *binds_tab* is expected from
        here, on the event loop and after the connection's earlier
        commands for the tab, and not from the moment its thread runs:
        a close of the tab by another connection that lands in between
        stands the bind down too (:meth:`RemoteTabs.expect_bind`).
        Once it is done, the machine's view stream is no longer kept
        for it (:meth:`RemoteViews.settled`, noted by
        :meth:`_dispatch_detached`) and is closed when nothing else
        uses it, in the background: the tab's next command does not
        wait for the close.
        """
        if binds_tab:
            self.remote_tabs.expect_bind(binds_tab, cmd)
        try:
            await self._dispatch_now(cmd, ctx)
        except Exception:  # noqa: BLE001 - a background task must not die silently
            logger.warning("Error handling client command %r", cmd["type"], exc_info=True)
        finally:
            if binds_tab:
                self.remote_tabs.bind_settled(cmd)
                machine = str(cmd["machine"])
                self.remote_views.settled(machine)
                self._spawn_reply(asyncio.to_thread(self.remote_views.release, machine))

    def _spawn_panel_reply(
        self, key: tuple[str, str, str], reply: Coroutine[Any, Any, None],
    ) -> None:
        """Run the subpanel forward *reply* in the background unless one like it is in flight.

        The subpanels poll every 30 s and a machine's answer can take
        longer (its app probe, a black-holed host's handshake); the
        forwards run on the default executor, which every client
        command shares.  A repeat of a poll whose predecessor is still
        waiting on the machine is dropped: the predecessor's reply is
        the answer the sender is waiting for, and the queue of
        forwards, and the executor threads they would hold, stay
        bounded by the number of connections.

        Args:
            key: ``(connection id, command, machine)`` of the forward.
            reply: The coroutine that sends the reply.
        """
        pending = self._panel_replies.get(key)
        if pending is not None and not pending.done():
            reply.close()
            logger.debug("%s for %s dropped: the previous one is still pending", *key[1:])
            return
        task = self._spawn_reply(reply)
        if task is not None:
            self._panel_replies[key] = task
            task.add_done_callback(
                functools.partial(self._forget_pending, self._panel_replies, key),
            )

    def stop_admitting(self) -> None:
        """Start no background reply and no repository command from here on: the daemon stops.

        The first step of :meth:`cancel_background_replies`, and all of
        it that a shutdown which keeps answering while it waits takes
        (the SIGTERM one, from its own thread: the replies in flight go
        on).  A Merge, a Git Commit or a Create PR pressed during that
        wait would start rewriting the repository behind the shutdown,
        which then waits for it too or cuts it at its forced exit.
        """
        self._closing = True

    async def cancel_background_replies(self) -> None:
        """Cancel and await every background reply and detached command (at shutdown).

        The threads they wait on (``asyncio.to_thread``) run to their
        own bounds; only the tasks, which would otherwise hold the
        loop open for a slow machine's answer, end here.  A command
        dispatched from here on (one received while the cancelled
        tasks are awaited) spawns no reply, so none outlives this.
        The brand's running sign-in hook, a child process, is ended
        too, and none is started from here on (a click may still be
        on its way to one, on a thread): it must not finish a login
        after the daemon is gone.
        """
        self.stop_admitting()
        self.signin.close()
        tasks = list(self._background_replies)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _forwarded_reply(
        self, endpoint: Any, forwarder: Callable[[str, dict[str, Any]], dict[str, Any] | None],
        machine: str, cmd: dict[str, Any], refetch_history: bool = False,
    ) -> None:
        """Answer *cmd*, stamped *machine*, with the reply of *forwarder* (run in a thread).

        A forwarder of a command without a reply returns ``None``.  One
        coroutine does the whole job (the nudge included) so that a
        queued reply closed unrun at shutdown leaves nothing nested in
        it unawaited.

        Args:
            endpoint: The requesting client's transport endpoint.
            forwarder: The command's entry of :attr:`forwarders`.
            machine: The registered machine the command names.
            cmd: The command.
            refetch_history: Whether *cmd* writes the machine's history
                (one of :attr:`history_writes`): every page is then nudged
                to refetch the merged history, as after a write here.
        """
        try:
            reply = await asyncio.to_thread(forwarder, machine, cmd)
            if reply is not None:
                await self._backend._reply_direct(endpoint, reply, str(cmd["type"]))
                if reply.get("type") == "skillInstall" and reply.get("status") == "installed":
                    # The machine's skills changed: its new list
                    # follows, as after an install here, in the
                    # folder's queue of lists.
                    self._spawn_list(
                        self._skills_queue(cmd, machine), {**cmd, "type": "getSkills"},
                        functools.partial(
                            self._forwarded_reply, endpoint, self.forwarders["getSkills"],
                            machine,
                        ),
                    )
        except Exception:  # noqa: BLE001 - a background task must not die silently
            logger.warning("forwarding %s to %s failed", cmd.get("type"), machine, exc_info=True)
        if refetch_history:
            self._backend._printer.broadcast({"type": "tasks_updated"})

    def _settle_lazy(self, cmd: dict[str, Any]) -> None:
        """Settle whether *cmd* gets the transcript in pieces it asks for (``lazy``).

        A chat page says with its ``ready`` how it loads transcripts,
        which the printer notes.  The replay of a ``resumeSession``
        that is not ``scoped`` (a history click) is one frame for every
        page showing the tab, whether this daemon replays it or the
        machine the command is forwarded to: it comes in pieces only
        when every other page connected loads transcripts that way
        (``WebPrinter.others_load_lazily``), else whole, as each of
        them can show it.

        Args:
            cmd: The validated command, stamped with its ``connId``.
        """
        if cmd["type"] == "ready":
            self._backend._printer.note_page(cmd["connId"], cmd.get("lazy") is True)
        elif (
            cmd["type"] == "resumeSession"
            and cmd.get("lazy") is True
            and not cmd.get("scoped")
            and not self._backend._printer.others_load_lazily(cmd["connId"])
        ):
            del cmd["lazy"]

    def _record_tab(self, tab_id: str, ctx: ApiContext) -> None:
        """Record *tab_id*, which an admitted command names, as touched by this connection.

        For local peers, records the connection's interest in the id
        with the printer's local-tab bookkeeping so task-event copies
        stamped with other tabs are withheld from the peer
        (``WebPrinter._local_clients_for_tab``).  The printer owns the
        per-connection set, under its own lock.

        Whose the tab is was settled before the command was admitted:
        a command names a tab before the tab registry lists it, and the
        registry noted then that a guest's connection named it
        (:meth:`TabRegistry.claim
        <kiss.server.tab_registry.TabRegistry.claim>` in
        :meth:`dispatch`), so the tab is that guest's when the command
        registers it.

        Args:
            tab_id: The non-empty frontend tab identifier.
            ctx: The transport context of the current call.
        """
        if ctx.is_local:
            self._backend._printer.register_local_tab(ctx.conn_state["conn_id"], tab_id)
        self._backend.user_browser.note_tab(ctx.conn_state["conn_id"], tab_id)

    async def _recv_auth_frame(self, websocket: Any, timeout: float) -> dict[str, Any] | None:
        """The peer's next frame as a JSON object, for the handshake.

        Args:
            websocket: The connection awaiting its credentials.
            timeout: Seconds to wait for the frame.

        Returns:
            The decoded object, or ``None`` when no frame came within
            *timeout* seconds, the socket closed, or the frame was not
            a JSON object; the caller refuses the peer then.
        """
        try:
            msg = json.loads(await asyncio.wait_for(websocket.recv(), timeout=timeout))
        except Exception:
            logger.debug(
                "Peer %s sent no usable auth frame", self._backend._client_ip(websocket),
                exc_info=True,
            )
            return None
        return msg if isinstance(msg, dict) else None

    def _is_local_auth(self, msg: Any, websocket: Any) -> bool:
        """Whether *msg* is an ``auth`` frame carrying this daemon's local token.

        Only a loopback peer can be local: the token travels in the
        endpoint file, which never leaves the machine.

        Args:
            msg: The decoded first frame.
            websocket: The connection it arrived on.

        Returns:
            True when the frame authenticates the peer as local.
        """
        if not isinstance(msg, dict) or msg.get("type") != "auth":
            return False
        token = _frame_token(msg)
        return (
            bool(token)
            and self._backend._peer_is_loopback(websocket)
            and passwords_equal(self._backend.local_token, token)
        )

    def _is_direct_loopback(self, websocket: Any) -> bool:
        """Whether *websocket* is a client on this machine reaching the daemon directly.

        True when the raw TCP peer is loopback AND the client IP the
        backend derives for it (:meth:`_client_ip`) is loopback too:
        the upgrade request carried no ``Cf-Connecting-Ip``,
        ``X-Forwarded-For``, ``X-Forwarded-Host`` or
        ``X-Forwarded-Proto``, so no tunnel or proxy relayed it.
        With no remote password set, :meth:`authenticate` admits direct
        loopback peers without a password on a non-``local_only`` daemon
        (excluding foreign browser pages), alongside local-token clients
        (step 0a) and registered machine-key links (step 0b).

        Args:
            websocket: The connection to classify.
        """
        backend = self._backend
        return backend._peer_is_loopback(websocket) and is_loopback_ip(
            backend._client_ip(websocket),
        )

    def _is_loopback_browser(self, websocket: Any) -> bool:
        """Whether *websocket* is a browser page opened at a loopback address.

        True when the raw TCP peer is loopback, the client IP the
        backend derives for it (:meth:`_client_ip`) is loopback too
        (the upgrade request carried no forwarded client IP), AND the
        request's ``Origin`` header names a loopback host -- the page
        the browser loaded from ``http://127.0.0.1:<port>`` or
        ``http://localhost:<port>`` -- on this connection's own local
        port (not another local server's port).  A visitor relayed by the local
        cloudflared tunnel also arrives from loopback, but with
        ``Cf-Connecting-Ip`` / ``X-Forwarded-For`` set; a program on
        this machine (another daemon's machine link, the Python
        client) sends no ``Origin``; a page relayed by some other
        proxy carries that proxy's public origin.  None of them is a
        loopback browser.

        Args:
            websocket: The connection to classify.

        Returns:
            True for a browser page served at a loopback address.
        """
        return self._is_direct_loopback(websocket) and _is_loopback_origin(
            _request_origin(websocket), _local_port(websocket),
        )

    def _is_foreign_page(self, websocket: Any) -> bool:
        """Whether *websocket* was opened by a browser page not served at a loopback address.

        A browser names the page that opens a WebSocket as ``Origin``
        and lets every page open one to 127.0.0.1: the same-origin
        policy does not bind WebSockets.  A page of another site shown
        by this machine's own browser therefore arrives as a direct
        loopback peer, and its origin (``null`` for a sandboxed frame
        or a file) is all that tells it from the web app opened here.
        A program sends no ``Origin``.  This daemon's own page is the
        one at its own loopback port, over either ``http`` or ``https``
        (:func:`_is_daemon_origin`); a page on another local port or a
        non-loopback site is foreign.  Being non-foreign only avoids the
        no-password refusal below -- skipping a configured password
        still requires :meth:`_is_loopback_browser`.

        Args:
            websocket: The connection to classify.
        """
        origin = _request_origin(websocket)
        return bool(origin) and not _is_daemon_origin(origin, _local_port(websocket))

    async def _admit_loopback_browser(
        self, msg: Any, websocket: Any, token: str
    ) -> Auth | None:
        """Admit a token-less ``auth`` frame from a loopback browser page, else ``None``.

        The web app opened at ``127.0.0.1`` on this machine itself needs
        no password, whatever its ``auth`` frame carries
        (:meth:`_is_loopback_browser`); the lockout, per bucket of
        addresses (:func:`~kiss.server.web_server._auth_bucket`), protects the
        password, which such a page is not guessing.  A private daemon
        (``local_only``) admits tokens only, so it never qualifies
        there — on the locked path of :meth:`authenticate` as little as
        on the normal one.

        Args:
            msg: The decoded first frame.
            websocket: The connection it arrived on.
            token: The frame's ``token`` as a string (``""`` when absent
                or not a string, see :func:`_frame_token`).

        Returns:
            The loopback :class:`Auth` after ``auth_ok`` was sent, or
            ``None`` when the frame or the peer does not qualify.
        """
        if self._backend.local_only or not isinstance(msg, dict) or msg.get("type") != "auth":
            return None
        if token or not self._is_loopback_browser(websocket):
            return None
        await websocket.send(_auth_ok(local=False))
        return _auth_result("loopback", msg)

    async def _admit_local(self, websocket: Any, msg: dict[str, Any]) -> Auth:
        """Answer ``auth_ok`` to a local-token client and return its :class:`Auth`.

        A non-link client that looks like the retired VS Code extension
        (:func:`_is_legacy_vscode_client`) is also sent a ``notice``
        event pointing it at the web app, which its webview displays.

        Args:
            websocket: The connection whose ``auth`` frame carried the
                local token.
            msg: That ``auth`` frame.

        Returns:
            The ``"local"`` :class:`Auth` of the client.
        """
        await websocket.send(_auth_ok(local=True))
        auth = _auth_result("local", msg)
        if not auth.link and _is_legacy_vscode_client(websocket):
            await websocket.send(_vscode_retired_notice(self._backend._loopback_url))
        return auth

    async def _refuse(self, websocket: Any, payload: dict[str, Any]) -> None:
        """Send *payload* and close *websocket*, both best-effort.

        Every refusal :meth:`authenticate` issues ends the handshake
        this way: the client learns WHY (instead of a bare close that
        leaves its loading overlay spinning) and the socket is closed.
        A send or close that fails is ignored; the peer is gone
        either way.

        Args:
            websocket: The client's WebSocket connection.
            payload: The ``auth_locked`` or ``error`` event to send.
        """
        try:
            await websocket.send(json.dumps(payload))
            await websocket.close()
        except Exception:
            pass

    async def _admit_machine(self, websocket: Any, msg: dict[str, Any], ip: str) -> Auth | None:
        """Run this daemon's end of the handshake of another machine's link.

        *msg* is an ``auth`` frame that carries a hello
        (:mod:`kiss.agents.sorcar.machine_channel`).  The steps; a peer
        refused at a validation or authorization step is told why
        (``machine_refused``, or ``auth_locked``) and the connection is
        closed, whereas a missing, timed-out, or non-JSON finish closes
        the connection without a refusal frame and a sealed-channel
        error aborts the transport:

        1. The hello is well formed and of a known version, and this
           daemon is not a private one (``local_only``).
        2. Its key is that of a registered machine
           (:meth:`~kiss.server.web_server.RemoteAccessServer._machine_keys`),
           or it asks to be enrolled and this daemon has a remote
           password.  While the peer's address is locked out, only a
           non-enrolment hello from a registered key is answered
           (anything else receives ``auth_locked`` without counting
           another failure): the lockout guards the password, which a
           registered machine is not guessing.  When the peer is not
           locked out, an unregistered key on a non-enrolment hello
           counts as a failed sign-in (an enrolment hello with a new
           key does not record a failure by itself; an invalid finish
           type, a bad signature, or a wrong password proof does).
        3. The hello is answered in the clear, signed with this
           machine's key.  From here every message of the connection
           is sealed (the connection's ``channel``), this daemon's
           refusals included.
        4. The peer's first sealed message (its finish) carries its
           signature over what both ends said.  One that does not
           verify counts as a failed sign-in.  The message may hold no
           more than a handshake needs
           (:data:`machine_channel.HANDSHAKE_MAX_BYTES
           <kiss.agents.sorcar.machine_channel.HANDSHAKE_MAX_BYTES>`):
           nothing larger is opened, or inflated, for a peer that has
           proved nothing.
        5. The registry is looked at again, the wait for the finish
           having been up to 30 s, and with that look, nothing awaited
           in between, the connection is registered as the machine's
           (:meth:`~kiss.server.web_server.RemoteAccessServer._register_link`):
           a machine removed before the look is refused as in step 2,
           and one removed after it has its connection closed by
           whoever watches the registry.
        6. The machine is admitted with ``auth_ok`` (``"local": true``),
           as a client with the local token is.  Each end seals long
           texts with Zstandard for an end whose first sealed message
           (the finish, this ``auth_ok``) says that it opens it, and
           deflates them for any other.  One that asked to be
           enrolled is served by :meth:`_enrol_machine` instead of
           steps 5 and 6 and not admitted: the link it dials next is a
           registered machine's.  Before it is told so, this daemon's
           own links to that machine end their back-off
           (:func:`machines.dial_anew
           <kiss.agents.sorcar.machines.dial_anew>`): a machine that
           dials this one is up and has this one registered, whatever
           it refused a link with before.  That takes nobody's word:
           a machine of another owner is dialled again as soon as it
           is heard from all the same.

        What the connection is for (``link``, ``parts``,
        ``userBrowser`` of :class:`Auth`) is read from the sealed
        finish and never from *msg*: the ``auth`` frame came in the
        clear, so a TLS-terminating intermediary (such as a tunnel)
        could otherwise tamper with how the connection is registered in
        :class:`~kiss.server.web_server.WebPrinter` (turning a request
        link into a task-event fan-out client by stripping ``link``,
        breaking ``part`` framing via ``parts``, or forging or
        suppressing ``userBrowser`` stream registration).

        Args:
            websocket: The connection *msg* arrived on.
            msg: The ``auth`` frame; only its hello is read.
            ip: The peer's address, for the lockout.

        Returns:
            The ``"local"`` :class:`Auth` of a registered machine, with
            its key; ``None`` for a peer that was refused or enrolled
            (the socket is then closed).
        """
        backend = self._backend
        try:
            hello = machine_channel.Hello.parse(msg["machine"])
        except machine_channel.ChannelError as error:
            await self._refuse(websocket, _machine_refused(str(error)))
            return None
        if backend.local_only:
            await self._refuse(websocket, _machine_refused(_LOCAL_ONLY_REFUSAL["text"]))
            return None
        registered = not hello.enrol and hello.key in backend._machine_keys()
        lock_remaining = backend._auth_lock_remaining(ip)
        if lock_remaining > 0.0 and not registered:
            await self._refuse(websocket, _auth_locked(lock_remaining))
            return None
        if hello.enrol:
            if not (await asyncio.to_thread(load_config)).get("remote_password", ""):
                await self._refuse(websocket, _machine_refused(_NO_ENROL_PASSWORD))
                return None
        elif not registered:
            await self._refuse_unregistered(websocket, hello.name, ip)
            return None
        try:
            answer, session = await asyncio.to_thread(_answered_hello, hello)
        except machine_channel.ChannelError as error:
            await self._refuse(websocket, _machine_refused(str(error)))
            return None
        except machines.MachineError as error:
            # Why stays in this daemon's log: the peer has proved nothing yet.
            logger.warning("Refusing the link of %r from %s: %s", hello.name, ip, error)
            await self._refuse(websocket, _machine_refused(_NO_OWN_KEY))
            return None
        await websocket.send(json.dumps(answer))
        websocket.channel = session.channel(client=False)
        finish = await self._recv_auth_frame(websocket, 30)
        if finish is None:
            await websocket.close()
            return None
        if finish.get("type") != machine_channel.FINISH_TYPE or not session.finished(
            hello.key, finish.get("signature"),
        ):
            backend._record_auth_failure(ip)
            logger.warning("Refusing the link of %r from %s: not signed", hello.name, ip)
            await self._refuse(websocket, _machine_refused(_UNSIGNED_HANDSHAKE))
            return None
        if hello.enrol:
            await self._enrol_machine(websocket, session, finish.get("proof"), hello.key, ip)
            return None
        if not backend._register_link(websocket, hello.key):
            await self._refuse_unregistered(websocket, hello.name, ip)
            return None
        websocket.channel.limit = machine_channel.MESSAGE_MAX_BYTES
        websocket.channel.zstd = machine_channel.opens_zstd(finish)
        # On a worker thread: the cache of the links is locked while a registry is read.
        await asyncio.to_thread(machines.dial_anew, machine_channel.encoded(hello.key))
        await websocket.send(_auth_ok(local=True, zstd=machine_channel.ZSTD))
        logger.info("The link of the machine %r from %s is admitted", hello.name, ip)
        return _auth_result("local", finish, machine=hello.key)

    async def _refuse_unregistered(self, websocket: Any, name: str, ip: str) -> None:
        """Refuse the link of the machine *name* at *ip*, whose key is not registered here.

        It counts as a failed sign-in.
        """
        self._backend._record_auth_failure(ip)
        logger.warning("Refusing the link of %r from %s: no such key here", name, ip)
        await self._refuse(websocket, _machine_refused(_UNREGISTERED_KEY))

    async def _enrol_machine(
        self, websocket: Any, session: machine_channel.Session, proof: object, key: bytes,
        ip: str,
    ) -> None:
        """Enrol the machine on *websocket*, which showed *proof* of the remote password; close it.

        The password is read as stored now and the lockout looked at
        once more, with no wait between that look and the compare:
        sockets that got this far together must not each try a
        password after the lockout engaged.  A wrong proof counts as a
        failed sign-in.  A machine that proved the password is sent
        ``auth_ok`` with this daemon's proof of it, and may from then
        on send a message of the size an admitted machine may.  Its one
        request (``machineEnrol``) is carried out only while its proof
        still proves the password, as stored when the request has
        come, and answered (:func:`_enrolment_reply`).

        Args:
            websocket: The connection, sealed by now.
            session: The session of its handshake.
            proof: What the machine showed in its first sealed message.
            key: The public key that signed the handshake.
            ip: The peer's address, for the lockout.
        """
        backend = self._backend
        password = (await asyncio.to_thread(load_config)).get("remote_password", "")
        lock_remaining = backend._auth_lock_remaining(ip)
        if lock_remaining > 0.0:
            await self._refuse(websocket, _auth_locked(lock_remaining))
            return
        if not password or not session.proves(password, True, proof):
            backend._record_auth_failure(ip)
            logger.warning("Refusing to enrol the machine at %s: wrong password", ip)
            await self._refuse(websocket, _machine_refused(_WRONG_ENROL_PASSWORD, "password"))
            return
        websocket.channel.limit = machine_channel.MESSAGE_MAX_BYTES
        await websocket.send(_auth_ok(local=True, proof=session.proof(password, False)))
        msg = await self._recv_auth_frame(websocket, 30)
        if msg is None or msg.get("type") != "machineEnrol":
            await websocket.close()
            return
        reply = await asyncio.to_thread(
            _enrolment_reply, backend, session, proof, key, msg.get("request"),
        )
        await websocket.send(json.dumps(reply))
        await websocket.close()

    def _auth_required(self) -> dict[str, Any]:
        """Return the ``auth_required`` event: the client is to send the remote password.

        The password is the one way in to a daemon that serves one
        user.  Called on a worker thread: a subclass that offers other
        ways in may read files to name them.
        """
        return {"type": "auth_required"}

    async def authenticate(self, websocket: Any) -> Auth | None:
        """Authenticate a WSS client with the ``auth`` handshake.

        Every client's entry point into the API: before a connection
        may issue any catalog command, its very first frames must
        complete this handshake.  The remote webapp's transport sends
        ``{"type": "auth", "password": ...}`` as soon as the socket
        opens; local Python clients send ``{"type": "auth", "token":
        ...}`` with the
        daemon's per-start local token read from the endpoint file
        (:mod:`kiss.agents.sorcar.local_endpoint`), whose 0600 mode gates the
        token to the owning user.

        Protocol serviced here, in order:

        0a. An ``auth`` frame carrying a ``token`` equal to the
           backend's ``local_token`` (constant-time compare) from a
           LOOPBACK peer is answered with ``auth_ok`` (``"local":
           true``) and returns ``"local"`` (checked before a machine
           hello if a loopback frame carries both).  A token from a
           non-loopback peer is never honoured, whatever the password
           setting; a wrong token on an ``auth`` frame counts as a
           wrong guess once it reaches the password check (not when the
           frame is routed to machine authentication in step 0b, nor
           when an earlier gate such as ``local_only``, the no-password
           check, or an active lockout refuses it first).  A token
           client that looks like the retired VS Code extension (no
           ``User-Agent`` and no ``Origin`` upgrade header, see
           :func:`_is_legacy_vscode_client`) is then also sent a
           ``notice`` event pointing it at the web app.
        0b. An ``auth`` frame that carries a hello (``machine``) is
           another daemon's machine link, wherever it comes from: on a
           daemon that is not ``local_only``, the handshake of
           :meth:`_admit_machine` admits a registered machine's key on
           a non-enrolment hello as ``"local"``, whatever the password
           setting or the lockout, and enrols a machine that proves the
           remote password when the peer IP is not locked out (even a
           previously registered key asking to enrol is subject to
           lockout before and during enrolment); a ``local_only``
           daemon refuses machine handshakes even for registered keys.
           Nothing below is tried for such a frame.
        0c. On a daemon that is not ``local_only``, an ``auth`` frame
           without a token from a LOOPBACK BROWSER
           (:meth:`_is_loopback_browser`: the raw TCP peer is loopback,
           :meth:`_client_ip` is loopback too, so the upgrade request
           carried no forwarded client IP, and its ``Origin`` names a
           loopback host) is answered with ``auth_ok`` (``"local":
           false``) whatever password it carries and returns
           ``"loopback"``: the web app opened at ``http://127.0.0.1``
           on the daemon's own machine needs no password, and no
           later frame of it is password-checked.  It gets no local
           privileges.  Visitors relayed by cloudflared also arrive
           from loopback but carry ``Cf-Connecting-Ip`` /
           ``X-Forwarded-For``; programs on this machine (machine
           links, the Python client) send no ``Origin``.  Neither is
           admitted by step 0c, so they remain subject to the daemon's
           other auth rules (local token in step 0a, machine-key
           handshake in step 0b, or the password / guest-token /
           empty-password rules below).  Any OTHER reverse proxy on
           loopback that neither sets a forwarded-IP header nor
           changes the page's origin would expose the daemon to
           everyone it relays.

        1. A client whose address is still rate-limited after too many
           failed logins (counted per IPv4 address and per IPv6 /64
           network, :func:`~kiss.server.web_server._auth_bucket`) is
           answered with ``auth_locked`` (carrying
           ``retry_after`` seconds) and closed — telling the client
           WHY instead of leaving its loading overlay spinning.  The
           local token (0a), a registered machine key on a
           non-enrolment hello to a non-``local_only`` daemon (0b), and
           the loopback browser (0c) are still admitted: the lockout
           guards the password, which none of them is guessing.
        2. When no ``remote_password`` is configured, a peer that is not
           direct loopback is refused (``error`` + close) before any
           credential is examined unless a machine key is registered
           here; while a machine key is registered, the peer's first
           frame is read first so a local-token client (0a) or a
           registered machine link (0b) can authenticate, and anything
           else is refused.  The check runs before the handshake
           AND again for every attempt (against a freshly re-loaded
           config), so it mirrors the transport's 403 gate
           (``RemoteAccessServer._process_request``) and also covers a
           password cleared at any point mid-handshake.  A direct
           loopback peer whose ``Origin`` names another site (a page
           of some website open in a browser on this machine, a
           DNS-rebound name) is refused the same way
           (:meth:`_is_foreign_page`): the browser lets any page
           connect to localhost, and with no password its empty probe
           would be the whole login.
        3. Otherwise up to two ``auth`` attempts are read: a correct
           password (a constant-time compare against the configured
           ``remote_password`` as re-loaded for that attempt, so a
           password change applies immediately) is answered with
           ``auth_ok``; the first wrong password elicits an
           ``auth_required`` retry prompt; the second failure is
           answered with an ``error`` event and the socket is closed.
           A first message that is not an ``auth`` at all closes the
           socket without counting a failed login.
        4. Only NON-EMPTY wrong guesses count toward the brute-force
           lockout: every fresh page load probes with the (possibly
           empty) password stored in ``localStorage``, and behind the
           shared cloudflared tunnel penalising that benign empty
           probe would let a handful of normal page loads lock the
           password prompt away from every visitor.

        Args:
            websocket: The client's WebSocket connection.

        Returns:
            The :class:`Auth` of the admitted client (``kind``
            ``"local"`` for a token-authenticated loopback client or
            key-authenticated machine connection, ``"loopback"`` for a
            direct loopback peer admitted without a password,
            ``"remote"`` for a password- or guest-token-authenticated
            one; ``link`` when its ``auth`` frame, or its sealed finish
            for a machine connection, declared it a daemon link),
            ``None`` when authentication failed or when a one-shot
            password enrolment completed without admitting a persistent
            client (the socket is already closed in either case).
        """
        backend = self._backend
        ip = backend._client_ip(websocket)
        lock_remaining = backend._auth_lock_remaining(ip)
        if lock_remaining > 0.0:
            # The lockout is per bucket (``web_server._auth_bucket``: an
            # IPv4 address, an IPv6 /64), and every peer reaching loopback
            # without a forwarded client IP shares 127.0.0.1 with the
            # machine's own clients: read one frame so a valid local
            # token, the password-free loopback browser page or a
            # registered machine still gets through, then refuse
            # everything else.
            logger.warning("Auth rate-limit hit for %s; closing socket", ip)
            msg = await self._recv_auth_frame(websocket, 30)
            try:
                if msg is not None and self._is_local_auth(msg, websocket):
                    return await self._admit_local(websocket, msg)
                if msg is not None and _carries_hello(msg):
                    return await self._admit_machine(websocket, msg, ip)
                auth = await self._admit_loopback_browser(msg, websocket, _frame_token(msg))
                if auth is not None:
                    return auth
            except Exception:
                logger.debug("Locked peer %s sent no usable frame", ip, exc_info=True)
            await self._refuse(websocket, _auth_locked(lock_remaining))
            return None
        # A direct loopback peer passes this gate whatever is stored and
        # skips the read: a job of the shared executor, it would make the
        # machine's own clients wait while every worker is busy.  While a
        # machine is registered the gate is the one in the loop below,
        # behind the frame that may be that machine's hello.
        if not self._is_direct_loopback(websocket) and not backend._machine_keys() and not (
            await asyncio.to_thread(load_config)
        ).get("remote_password", ""):
            # Defense in depth for the empty-password localhost-only
            # lockdown (primary gate: the transport's
            # ``_process_request`` refuses non-loopback peers with 403
            # before the WS upgrade).  Re-applied per attempt below,
            # so clearing the password at ANY point before a frame is
            # examined refuses an already-admitted non-loopback peer.
            # A peer relayed to loopback (the tunnel, a proxy) is not
            # local either: ``password_accepted("", "")`` would admit
            # it with no password at all.  A private daemon says why
            # in its own words: a password would not get it in.
            logger.warning(_NO_PASSWORD_LOG, ip)
            await self._refuse(
                websocket,
                _LOCAL_ONLY_REFUSAL if backend.local_only else _NO_PASSWORD_REFUSAL,
            )
            return None
        try:
            for is_retry, timeout in ((False, 30), (True, 60)):
                msg = await self._recv_auth_frame(websocket, timeout)
                if msg is None:
                    await websocket.close()
                    return None
                # The local token first: it is a 256-bit secret the
                # lockout below exists to protect passwords from, and
                # the lockout must never shut the machine's own
                # clients out (see the pre-recv check above).
                if self._is_local_auth(msg, websocket):
                    return await self._admit_local(websocket, msg)
                if _carries_hello(msg):
                    return await self._admit_machine(websocket, msg, ip)
                if backend.local_only:
                    # The private daemon admits no password at all.
                    await self._refuse(websocket, _LOCAL_ONLY_REFUSAL)
                    return None
                token = _frame_token(msg)
                auth = await self._admit_loopback_browser(msg, websocket, token)
                if auth is not None:
                    return auth
                # Re-load the configured password before every compare
                # so a change made while this connection awaited
                # credentials takes effect NOW.  Without the reload, a
                # stale snapshot taken at handshake start would keep
                # accepting the OLD password — and, worse, clearing the
                # password would not subject an already-admitted
                # non-loopback peer to the localhost-only rule below.
                stored_password = (
                    await asyncio.to_thread(load_config)
                ).get("remote_password", "")
                # A page of another site in this machine's browser is
                # not this machine's client either: the empty password
                # below would admit it (:meth:`_is_foreign_page`).
                if not stored_password and (
                    not self._is_direct_loopback(websocket) or self._is_foreign_page(websocket)
                ):
                    logger.warning(_NO_PASSWORD_LOG, ip)
                    await self._refuse(websocket, _NO_PASSWORD_REFUSAL)
                    return None
                # Re-check the lockout BEFORE comparing or accepting the
                # submitted credential, with no await between this check
                # and the compare: a peer socket may have tripped the
                # per-bucket threshold while this already-admitted
                # connection was waiting for the user's input or for the
                # config reload above.  Without this check, any number
                # of sockets admitted while the failure count was below
                # the limit could still redeem a guessed password after
                # the lock engaged.
                lock_remaining = backend._auth_lock_remaining(ip)
                if lock_remaining > 0.0:
                    logger.warning(
                        "Auth rate-limit engaged while %s awaited "
                        "credentials; closing socket", ip,
                    )
                    await self._refuse(websocket, _auth_locked(lock_remaining))
                    return None
                client_pw = str_field(msg, "password")
                if msg.get("type") == "auth" and not token and password_accepted(
                    client_pw, stored_password,
                ):
                    await websocket.send(_auth_ok(local=False))
                    # With no password set only a direct loopback peer
                    # that is no page of another site
                    # gets here (the gate above): it is admitted as a
                    # loopback client, never password-checked per
                    # frame, like a browser opened at 127.0.0.1.  A
                    # password-authenticated client is "remote".
                    return _auth_result(
                        "remote" if stored_password else "loopback", msg, stored_password,
                    )
                # An allowed user's browser sends the session token it
                # was handed at its sign-in where the others send the
                # password (:mod:`kiss.server.users`).  One that gets
                # nobody in (any more) is a wrong password.
                session = backend._user_session(client_pw)
                if msg.get("type") == "auth" and not token and session:
                    await websocket.send(_auth_ok(local=False))
                    return _auth_result("remote", msg, token=session)
                if msg.get("type") != "auth":
                    # No password was tried: close without the
                    # "not correct" verdict, on either attempt.
                    await websocket.close()
                    return None
                if client_pw or token:
                    backend._record_auth_failure(ip)
                # Re-check the lockout AFTER recording this failure so a
                # wrong guess that crosses the brute-force threshold is
                # denied its remaining attempt(s) immediately — including
                # the concurrent case where several sockets were admitted
                # together while the failure count was still below the
                # limit.  Without this the single check before the loop
                # could be bypassed by racing connections or a serial
                # attempt that trips the threshold on its first guess.
                lock_remaining = backend._auth_lock_remaining(ip)
                if lock_remaining > 0.0:
                    logger.warning(
                        "Auth rate-limit tripped mid-handshake for %s; "
                        "closing socket", ip,
                    )
                    await self._refuse(websocket, _auth_locked(lock_remaining))
                    return None
                if not is_retry:
                    await websocket.send(
                        json.dumps(await asyncio.to_thread(self._auth_required)),
                    )
            # ``code`` lets the webapp shim tell this apart from other
            # pre-auth errors (it shows the text inside the password
            # dialog and keeps the dialog open across the close below).
            await self._refuse(websocket, {
                "type": "error",
                "code": "auth_failed",
                "text": "That password is not correct. Try again.",
            })
            return None
        except Exception:
            logger.debug("WS auth failed", exc_info=True)
            try:
                await websocket.close()
            except Exception:
                pass
            return None

    async def forward(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Run *cmd* on the backend agent server.

        The default handler: commands with no daemon-side special
        casing (``run``, ``stop``, ``getModels``, ``getConfig``,
        ``getHistory``, ``complete``, …) are executed by the backend
        ``AgentServer`` in the thread-pool executor.

        Args:
            cmd: The validated, connection-stamped command.
            ctx: The transport context of the current call (unused).
        """
        await self._backend._run_cmd(cmd)

    async def resume_session(
        self, cmd: dict[str, Any], ctx: ApiContext,
    ) -> None:
        """Resume a chat session in the issuing tab.

        Translates the wire field ``id`` to the backend's
        ``chatId`` (:func:`translate_client_command`), then forwards.

        Args:
            cmd: The ``resumeSession`` command.
            ctx: The transport context of the current call.
        """
        await self.forward(translate_client_command(cmd), ctx)

    async def worktree_action(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Merge, discard or detach a tab's pending worktree in the background.

        The backend's ``worktreeAction`` handler reports through a
        tab-stamped ``worktree_result`` broadcast and claims the tab's
        ``is_merging`` flag atomically before it starts, so a second
        click is refused and a ``run`` on the tab is turned down while
        it works.  A merge generates its commit message with an LLM
        call and may run the merge-conflict SEA for minutes, and each
        connection's commands are dispatched one at a time, so the
        command runs as a background task: a ``stop`` of another tab's
        task, a ``submit`` or the transport's ``ping`` sent right after
        the click is not held up behind the merge.

        Args:
            cmd: The ``worktreeAction`` command.
            ctx: The transport context of the current call (unused).
        """
        self._spawn_reply(self._forward_detached(cmd))

    async def office_convert(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Convert a legacy office file for KISS Office in the background.

        The backend's ``officeConvert`` handler has LibreOffice convert
        the file and answers the sender with ``officeConverted``.  That
        takes seconds for a common file and up to two minutes for a
        huge one, and each connection's commands are dispatched one at a
        time, so the command runs as a background task, as
        :meth:`worktree_action` does: what the page sends next is not
        held up behind the conversion.

        Args:
            cmd: The ``officeConvert`` command.
            ctx: The transport context of the current call (unused).
        """
        self._spawn_reply(self._forward_detached(cmd))

    async def autocommit_action(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Run the Git Commit button's command on the backend.

        The backend reports through a tab-stamped ``autocommit_done``
        broadcast, which a daemon-link peer is never sent.  Another
        daemon forwards the Git Commit of a tab picked onto this
        machine over such a link and waits for that event as the
        reply, so a link's command is stamped ``replyTo`` with its
        connection id and the backend sends that connection its own
        copy of the outcome (``_commit_main_tree`` of
        :mod:`kiss.server.merge_flow`).

        Args:
            cmd: The ``autocommitAction`` command.
            ctx: The transport context of the current call.
        """
        await self._forward_press(cmd, ctx)

    async def create_pr_action(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Run the Create PR button's command on the backend.

        Its tab-stamped ``pr_done`` reaches a daemon-link peer the way
        the Git Commit's ``autocommit_done`` does: through the
        ``replyTo`` stamp of :meth:`autocommit_action`
        (``_create_pr`` of :mod:`kiss.server.pr_flow`).

        Args:
            cmd: The ``createPrAction`` command.
            ctx: The transport context of the current call.
        """
        await self._forward_press(cmd, ctx)

    async def _forward_press(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Forward a button press whose outcome is a tab-stamped event, stamped ``replyTo``.

        Args:
            cmd: The ``autocommitAction`` or ``createPrAction`` command.
            ctx: The transport context of the current call.
        """
        if self._closing:
            return  # The daemon is stopping (:meth:`stop_admitting`).
        # The stamp is this daemon's alone: a client's own ``replyTo``
        # must not aim another connection's reply.
        cmd["replyTo"] = cmd["connId"] if ctx.conn_state.get("link") else ""
        await self.forward(cmd, ctx)

    async def _forward_detached(self, cmd: dict[str, Any]) -> None:
        """Run *cmd* on the backend; log a failure instead of dying silently.

        Args:
            cmd: The validated, connection-stamped command.
        """
        try:
            await self._backend._run_cmd(cmd)
        except Exception:  # noqa: BLE001 - a background task must not die silently
            logger.warning("%s command failed", cmd.get("type", ""), exc_info=True)

    async def ready(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Initialize a (re)loaded chat page.

        Sanitizes the command's ``restoredTabs`` (warnings included)
        and writes the cleaned list back for the backend's ready
        handler, then fans the command out through it (models / input
        history / config / session replay).  The tabs are those of
        the user whose tabs the command names (:meth:`_tab_user`):
        another daemon's connection sends the ``ready`` of its own
        users, and one of a guest is answered nothing of the tabs of
        this machine's owner.

        Args:
            cmd: The ``ready`` command.
            ctx: The transport context of the current call.
        """
        cmd["restoredTabs"] = self._backend._sanitized_restored_tabs(cmd)
        await self._backend._handle_ready(cmd, ctx.endpoint, self._tab_user(cmd, ctx))

    async def submit(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Start a task from a chat page's ``submit``.

        The backend translates the ``submit`` into a ``run`` (path
        resolution, follow-up routing) including the path-only
        shortcut: a prompt that is just the path of an existing file is
        answered on the submitting connection with the file's
        ``fileContent`` and starts no task.

        Args:
            cmd: The ``submit`` command.
            ctx: The transport context of the current call; its
                endpoint receives a path-only prompt's reply.
        """
        await self._backend._handle_submit(cmd, ctx.endpoint)

    async def open_file(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Serve a clicked file link.

        A client clicked a file or directory link in a chat page.  The
        daemon resolves the path (``~``, the tab's work dir, its pending
        worktree) and answers with the file's content (or a plain-text
        directory listing) for an in-page content tab.  A binary file
        no tab can show is answered ``unsupported``: the client says in
        a tab what it is, with buttons that have it opened by the
        default application (``openWithDefaultApp``) or download it.

        Args:
            cmd: The ``openFile`` command.
            ctx: The transport context of the current call.
        """
        await self._backend._handle_open_file(cmd, ctx.endpoint)

    async def save_file(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Write a remote-web client's edits back to a file on disk.

        The remote webapp opens a file (``openFile``) in an editable
        Monaco editor inside a content tab; Ctrl/Cmd+S or the tab's
        Save button sends the editor's full text here.  The file must
        already exist (the editor never creates files) and is replaced
        atomically; the ``version`` stamp taken from the ``fileContent``
        reply lets the daemon refuse to overwrite a file that changed
        on disk since it was opened unless ``force`` is set.  The reply
        is a ``fileSaved`` event sent to the requester only.

        Args:
            cmd: The ``saveFile`` command (``path``, ``content``,
                optional ``workDir``, ``tabId``, ``token``, ``version``,
                ``force``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_save_file(cmd, ctx.endpoint)

    async def open_in_browser(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Open an HTML file in the default browser of the daemon's machine.

        The "Open in Browser" button of an HTML content tab sends this
        when its page runs on the daemon's own machine and the daemon
        can start a browser there.  The path is resolved like
        ``openFile`` resolves it and must name an existing ``.html`` /
        ``.htm`` file.  The reply is an ``openInBrowserResult`` event
        sent to the requester only; when nothing opened, the page shows
        the document through ``stageHtmlView`` instead.

        The opener can wait a few seconds for a launcher that fails at
        once, and each connection's commands are dispatched one at a
        time, so the reply is produced by a background task.

        Args:
            cmd: The ``openInBrowser`` command (``path``, optional
                ``workDir``, ``tabId``, and a ``token`` the reply echoes).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._backend._handle_open_in_browser(cmd, ctx.endpoint))

    async def open_with_default_app(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Open a file no tab can show with its default application on the daemon's machine.

        The "Open with Default App" button of the tab of a file that
        ``openFile`` answers ``unsupported`` (binary, and neither a
        PDF, an image, a video nor a sound file, or past its cap)
        sends this when the page runs on the daemon's own machine and
        the daemon can start programs there.  The path is resolved like
        ``openFile`` resolves it and must name an existing regular
        file; the operating system's file association picks the
        application, and a program (a native executable, a type the
        shell runs) is never started.  The reply is an
        ``openWithDefaultAppResult`` event sent to the requester only.
        The command is this daemon's own: it is never forwarded to a
        registered machine, whose screen the user is not at.

        The opener can wait a few seconds for a launcher that fails at
        once, and each connection's commands are dispatched one at a
        time, so the reply is produced by a background task.

        Args:
            cmd: The ``openWithDefaultApp`` command (``path``, optional
                ``workDir``, ``tabId``, and a ``token`` the reply echoes).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._backend._handle_open_with_default_app(cmd, ctx.endpoint))

    async def stage_html_view(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Keep an HTML document for the browser tab a page is opening on it.

        The "Open in Browser" button of an HTML content tab, on a page
        that cannot have the daemon open the file (a remote page, a
        headless daemon, a file of a registered machine): the page
        uploads the document its preview shows under a random ``token``
        and opens ``/view/<token>/<name>`` in a new tab, which the
        daemon answers with the document.  There is no reply.

        Args:
            cmd: The ``stageHtmlView`` command (``token``, ``html``,
                optional ``name``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_stage_html_view(cmd)

    async def check_paths(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Report which file paths exist to the requesting client.

        The chat page linkifies file-path-looking strings in event
        panel contents lazily: a path only becomes a clickable link
        after this check confirms that clicking it (``openFile``)
        would actually open something — a file or a directory — with
        the same resolution ``openFile`` applies.

        Args:
            cmd: The ``checkPaths`` command.
            ctx: The transport context of the current call.
        """
        await self._backend._handle_check_paths(cmd, ctx.endpoint)

    async def get_replay_image(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Serve a picture a replayed transcript left out, to the asking client.

        A replay carries each picture of a ``tool_result`` as a
        ``lazy: {taskId, index}`` handle; the chat page asks for the
        picture with it when the picture comes into view.  A request
        stamped ``machine`` (the tab is bound to a registered machine,
        whose transcript it is) never reaches this handler:
        :meth:`dispatch` forwards it to the machine's daemon and relays
        its reply (:func:`~kiss.server.sidebar_panels.machine_replay_image_reply`).

        Args:
            cmd: The ``getReplayImage`` command (``taskId``, ``index``,
                optional ``token``, ``machine``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_get_replay_image(cmd, ctx.endpoint)

    async def get_task_events(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Serve a piece of a lazily loaded transcript, to the asking client.

        A page that loads transcripts in pieces (``lazy`` on its
        ``ready`` and ``resumeSession``) is sent a task's folded panels
        only when the reader opens them: it asks with the handle the
        folded panel carries.  A request stamped ``machine`` (the tab
        is bound to a registered machine, whose transcript it is) never
        reaches this handler: :meth:`dispatch` forwards it to the
        machine's daemon and relays its reply
        (:func:`~kiss.server.sidebar_panels.machine_task_events_reply`).

        Args:
            cmd: The ``getTaskEvents`` command (``taskId``, optional
                ``seg``, ``upto``, ``token`` and ``machine``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_get_task_events(cmd, ctx.endpoint)

    async def get_task_timeline(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Serve the timeline of a task's sub-agents as an SVG chart, to the asking client.

        The Timeline line of compact mode asks for the chart of the
        task its tab runs when the reader opens the line, and again
        while it stays open.  A request stamped ``machine`` (the tab
        is bound to a registered machine, whose history holds the
        task) never reaches this handler: :meth:`dispatch` forwards it
        to the machine's daemon and relays its reply
        (:func:`~kiss.server.sidebar_panels.machine_task_timeline_reply`).

        Args:
            cmd: The ``getTaskTimeline`` command (``taskId``, optional
                ``token`` and ``machine``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_get_task_timeline(cmd, ctx.endpoint)

    async def get_task_update(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Report the ``/eta`` agent's task update to a chat page.

        The webapp polls this command while the visible tab's task
        runs and its update is on screen: the top of the chat's open
        Task Info line (in compact mode, the Live card) shows the
        :mod:`~kiss.agents.seas.eta.eta_sea` agent's short answer to
        what that task has done so far, its partial results and the
        time it has left.  The agent runs as a sub-agent of the task,
        in the task's chat, and its cost counts towards the task.  A
        poll starts a run when the task has none yet or the last one
        ended 30 minutes ago (5 minutes ago while a page has the
        task's chat on its screen, which the page says with
        ``visible: true`` once a minute and takes back with
        ``visible: false``), and a poll with ``refresh: true`` (the
        update's refresh button, or the user putting the chat on
        screen in the place of another) starts one at once when none
        is in flight and the sender may send the task a message (a
        reader's refresh is answered like a plain poll).  The daemon polls
        every running top-level task itself as well, so the page's
        poll mostly fetches an update the daemon already has.  The
        direct ``taskUpdate`` reply goes back
        to the asking endpoint, local or remote.  A poll stamped
        ``machine`` (the tab is bound to a registered machine, where
        its task runs) never reaches this handler: :meth:`dispatch`
        forwards it to the machine's daemon and relays its reply
        (:func:`~kiss.server.sidebar_panels.machine_task_update_reply`).

        Args:
            cmd: The ``getTaskUpdate`` command (``tabId``, optional
                ``knownSig``, ``token``, ``refresh``, ``visible``,
                ``machine``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_get_task_update(cmd, ctx.endpoint)

    async def get_cron_jobs(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send a client the scheduled cron jobs for its Schedule subpanel.

        The right sidebar's "Schedule" subpanel polls this command.
        The direct reply, to whichever endpoint (local or remote)
        asked, is ``{"type": "cronJobs", "jobs": [...]}`` with the
        rows of :func:`kiss.server.sidebar_panels.cron_jobs_report`,
        each linked to its last run when the sender may see that task.

        Args:
            cmd: The ``getCronJobs`` command (no fields).
            ctx: The transport context of the current call.
        """
        jobs = await asyncio.to_thread(
            sidebar_panels.cron_jobs_report, access.visible_tasks_sql(access.viewer_of(cmd)),
        )
        await self._backend._reply_direct(
            ctx.endpoint, {"type": "cronJobs", "jobs": jobs}, "getCronJobs"
        )

    async def get_apps_status(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send a client every third-party agent's authentication status and accounts.

        Feeds the right sidebar's "Connectors" subpanel.  The direct
        reply is that of :func:`kiss.server.sidebar_panels.apps_reply`:
        ``{"type": "appsStatus", "apps": [...]}`` (a cached probe
        subprocess; ``refresh: true`` — the subpanel's refresh button,
        or an app waiting for its connect task — probes again, and
        refreshes that overlap share one probe) with the ``run`` and
        ``serial`` that order the replies.  The reply repeats
        ``refresh`` (true or false): the page's refresh button spins
        until the refresh's reply comes, whatever cached poll answers
        before it.

        A probe takes seconds, and each connection's commands are
        dispatched one at a time, so the reply is produced by a
        background task: a ``submit`` or ``stop`` sent right after the
        poll is not held up behind the probe.  A guest who closed their
        files before that task got to them is answered as at the door
        (:func:`kiss.server.sidebar_panels.apps_reply_to`).

        Args:
            cmd: The ``getAppsStatus`` command (optional ``refresh``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "getAppsStatus", {"refresh": bool(cmd.get("refresh"))},
            sidebar_panels.apps_reply_to, cmd,
        ))

    async def app_action(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Apply a button of an account in an app's accounts window and send the fresh status.

        A click on a tile of the "Connectors" subpanel opens the window
        of the app's accounts.  An account's ``stopChannel`` ends its
        task channel (the always-on gateway that runs the messages of
        one of its chats as tasks); its ``disconnect`` also forgets the
        account's sign-in on this machine
        (:func:`kiss.server.sidebar_panels.app_action`).
        The direct reply is an ``appsStatus`` message (as for
        ``getAppsStatus``) carrying the ``action``, the ``app`` and the
        ``account`` it named and an ``error`` text when it did not go
        through; after an action that raised it carries those and no
        ``apps``.  The page shows the action as under way until this
        reply.  A disconnect probes the apps again, which takes seconds,
        so the reply is produced by a background task like that of
        ``getAppsStatus``.

        Args:
            cmd: The ``appAction`` command (``action``, ``app`` and the
                ``account``, without which it is on the account
                ``default``; an ``account`` that is no string names
                none, and the action is refused:
                :func:`kiss.server.sidebar_panels.action_account`).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "appAction", {}, sidebar_panels.app_action,
            str_field(cmd, "action"), str_field(cmd, "app"), sidebar_panels.action_account(cmd),
        ))

    async def get_skills(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send a client the skills the agent can use.

        Feeds the list of the Skills tab of the right sidebar's "Skills
        · Extensions · Plugins" subpanel.  The direct reply is the ``skills``
        event of
        :func:`kiss.agents.sorcar.skill_install.skills_reply`: the
        bundled and the user's skills plus the project skills of the
        command's ``workDir`` (the daemon's work dir when it has none).
        It names that ``workDir`` ("" for none): the page drops the
        list of another folder than the one it browses by then.  The
        lists of a folder are answered one after another, in the
        connection's queue that the list following an installed skill
        joins too (:meth:`_skills_queue`): an older list never lands
        after the fresh one.

        Args:
            cmd: The ``getSkills`` command (optional ``workDir``).
            ctx: The transport context of the current call.
        """
        self._spawn_skills_reply(ctx.endpoint, cmd)

    def _spawn_skills_reply(self, endpoint: Any, cmd: dict[str, Any]) -> None:
        """Queue the ``skills`` reply for the folder of *cmd* in the folder's queue of lists.

        Of the lists waiting together only the last is made
        (:meth:`_spawn_list`).

        Args:
            endpoint: The requesting client's transport endpoint.
            cmd: The ``getSkills`` or ``installSkill`` command
                (``connId``, optional ``workDir`` and ``listGeneration``).
        """
        self._spawn_list(
            self._skills_queue(cmd, ""), cmd, functools.partial(self._skills_reply, endpoint),
        )

    def _skills_reply(self, endpoint: Any, cmd: dict[str, Any]) -> Coroutine[Any, Any, None]:
        """Return the coroutine that sends *endpoint* the ``skills`` list for the folder of *cmd*.

        The list repeats the ``listGeneration`` of *cmd*
        (:func:`sidebar_panels.list_echo`).
        """
        stamp = {"workDir": str_field(cmd, "workDir"), **sidebar_panels.list_echo(cmd)}
        return self._reply_from_thread(
            endpoint, "getSkills", stamp,
            skill_install.skills_reply, self._backend._cmd_work_dir(cmd),
        )

    def _spawn_list(
        self, key: tuple[str, str, str], cmd: dict[str, Any],
        reply_of: Callable[[dict[str, Any]], Coroutine[Any, Any, None]],
    ) -> None:
        """Queue the reply ``reply_of(cmd)`` to the Skills list *cmd* in queue *key*, newest only.

        A list queued behind another replaces it when both wait
        (``newest_only`` of :meth:`_spawn_after`): it then answers the
        refresh the replaced one was asked for too, so *cmd* is made
        with the highest ``listGeneration`` asked for in the queue
        since it was last empty (:attr:`_list_generations`).

        Args:
            key: The queue of :attr:`_pending_reads`.
            cmd: The list's command (a ``getSkills``, a ``getPackages``,
                the ``installSkill`` whose list follows it).
            reply_of: Makes the reply's coroutine from the command.
        """
        asked = request_generation(cmd, "listGeneration")
        queued = self._list_generations.get(key, 0) if key in self._pending_reads else 0
        if queued > asked:
            cmd = {**cmd, "listGeneration": queued}
        self._spawn_after(self._pending_reads, key, reply_of(cmd), newest_only=True)
        task = self._pending_reads.get(key)
        if task is None:
            self._list_generations.pop(key, None)
            return
        self._list_generations[key] = max(asked, queued)
        task.add_done_callback(functools.partial(self._forget_list_generation, key))

    def _forget_list_generation(self, key: tuple[str, str, str], task: asyncio.Task[None]) -> None:
        """Drop the ``listGeneration`` of queue *key* once *task*, its last list, is done."""
        if key not in self._pending_reads:
            self._list_generations.pop(key, None)

    async def search_skills(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Search the skills.sh registry for the Skills subpanel.

        The direct reply is the ``skillSearch`` event of
        :func:`kiss.agents.sorcar.skill_install.search_reply`: the
        registry's skills for ``query``, the most installed first (its
        all-time leaderboard for a query under two characters), or its
        ``error``, and the command's ``generation`` (0 when it had
        none): the page shows the answer to its newest search only,
        and two searches may ask for the same text.  The registry may
        take seconds to answer, so the reply is produced by a
        background task, like an app probe's.

        Args:
            cmd: The ``searchSkills`` command (``query``, optional
                ``workDir`` and ``generation``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "searchSkills", {"generation": request_generation(cmd)},
            skill_install.search_reply,
            str_field(cmd, "query"), self._backend._cmd_work_dir(cmd),
        ))

    async def install_skill(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Check a registry skill for vulnerabilities and install it.

        The + button of a found skill in the Skills subpanel.  The
        direct reply is the ``skillInstall`` event of
        :func:`kiss.agents.sorcar.skill_install.install_reply`, which
        downloads the skill, checks it (rules, the registry's audits
        and a model's reading) and installs it only when the check
        allows; ``review`` is the user's answer to a ``review`` reply,
        that reply's ``review``, and installs the files the reply was
        about.  A fresh
        ``skills`` event follows an install, naming the command's
        ``workDir`` as a ``getSkills`` reply does.  The download and
        the model call take from seconds to minutes, so all of it runs
        in a background task.

        Args:
            cmd: The ``installSkill`` command (``id``, optional
                ``review`` and ``workDir``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_skill_install(ctx.endpoint, cmd))

    async def _reply_skill_install(self, endpoint: Any, cmd: dict[str, Any]) -> None:
        """Install in a thread; send the ``skillInstall`` reply and, after an install, ``skills``.

        Args:
            endpoint: The requesting client's transport endpoint.
            cmd: The ``installSkill`` command (``id``, optional
                ``review`` and ``workDir``: the folder whose project
                skills count as installed and which the ``skills``
                event lists and names).
        """
        try:
            reply = await asyncio.to_thread(
                skill_install.install_reply, str_field(cmd, "id"), str_field(cmd, "review"),
                self._backend._cmd_work_dir(cmd),
            )
            await self._backend._reply_direct(endpoint, reply, "installSkill")
            if reply["status"] == "installed":
                self._spawn_skills_reply(endpoint, cmd)
        except Exception:  # noqa: BLE001 - a background task must not die silently
            logger.warning("installSkill reply failed", exc_info=True)

    async def _reply_from_thread(
        self, endpoint: Any, command: str, stamp: dict[str, Any],
        reply_of: Callable[..., dict[str, Any]], *args: Any,
    ) -> None:
        """Send *endpoint* the reply to *command* that ``reply_of(*args)`` returns from a thread.

        Args:
            endpoint: The requesting client's transport endpoint.
            command: The command that is answered, for the log.
            stamp: What the reply repeats of the command (a search's
                ``generation``).
            reply_of: Builds the reply; it blocks on the network, on a
                model call or on the disk.
            args: The arguments of *reply_of*.
        """
        try:
            reply = await asyncio.to_thread(reply_of, *args)
            await self._backend._reply_direct(endpoint, {**reply, **stamp}, command)
        except Exception:  # noqa: BLE001 - a background task must not die silently
            logger.warning("%s reply failed", command, exc_info=True)

    async def delete_skill(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Delete a skill of the user's or of the project.

        The confirmed trash button of a skill in the Skills subpanel.
        The direct reply is the ``skillDelete`` event of
        :func:`kiss.agents.sorcar.skill_install.delete_reply`: ``ok``
        when the folder of the skill ``name`` that the agent takes
        from ``source`` was removed, else the ``message`` that says
        why not (a skill that comes with Sorcar, an extension or a
        plugin is never deleted).  It names the command's ``workDir``
        when the command has one, and none otherwise: the page drops
        the answer for another folder than the one it shows by then.
        No list follows: the page asks for it.  A folder may take a
        while to remove, so the reply is produced by a background
        task.

        Args:
            cmd: The ``deleteSkill`` command (``name``, ``source``,
                optional ``workDir``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "deleteSkill", sidebar_panels.named_work_dir(cmd),
            skill_install.delete_reply,
            str_field(cmd, "name"), str_field(cmd, "source"), self._backend._cmd_work_dir(cmd),
        ))

    async def get_packages(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send a client the installed extensions or plugins.

        Feeds the list of the Extensions or of the Plugins tab of the
        right sidebar's "Skills · Extensions · Plugins" subpanel.  The direct
        reply is the ``packages`` event of
        :func:`kiss.agents.sorcar.package_install.packages_reply`: the
        packages of ``kind`` (``extension`` or ``plugin``) with what
        the agent uses of each and what it still needs, or the
        ``error`` of a kind that is neither.  It repeats the command's
        ``listGeneration`` (:func:`sidebar_panels.list_echo`).

        Args:
            cmd: The ``getPackages`` command (``kind``, optional
                ``listGeneration``).
            ctx: The transport context of the current call.
        """
        reply = await asyncio.to_thread(package_install.packages_reply, str_field(cmd, "kind"))
        reply.update(sidebar_panels.list_echo(cmd))
        await self._backend._reply_direct(ctx.endpoint, reply, "getPackages")

    async def search_packages(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Search the catalogue of extensions or the marketplaces of plugins.

        The direct reply is the ``packageSearch`` event of
        :func:`kiss.agents.sorcar.package_install.search_reply`: the
        packages of ``kind`` found for ``query`` (each row says where
        it is installed from and whether it is installed), or its
        ``error``, and the command's ``generation`` (0 when it had
        none), as a ``skillSearch`` has it.  The catalogues are
        downloads, so the reply is produced by a background task.

        Args:
            cmd: The ``searchPackages`` command (``kind``, optional
                ``query`` and ``generation``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "searchPackages", {"generation": request_generation(cmd)},
            package_install.search_reply, str_field(cmd, "kind"), str_field(cmd, "query"),
        ))

    async def install_package(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Check an extension or a plugin for vulnerabilities and install it.

        The + button of a found package in the Extensions or the
        Plugins tab.  The direct reply is the ``packageInstall`` event
        of :func:`kiss.agents.sorcar.package_install.install_reply`,
        which downloads the folder ``path`` of the GitHub repository
        ``repo`` at ``ref`` (the fields of the row), checks it (rules,
        what its MCP servers would run, a model's reading) and installs
        it only when the check allows; ``review`` is the user's
        answer to a ``review`` reply, that reply's ``review``, and
        installs the files the reply
        was about.  No list follows: the page asks for it.  The
        download and the model call take from seconds to minutes, so
        all of it runs in a background task.

        Args:
            cmd: The ``installPackage`` command (``kind``, ``id``,
                ``repo``, ``ref``, ``path``, ``name``, optional
                ``review``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "installPackage", {}, package_install.install_reply,
            str_field(cmd, "kind"), str_field(cmd, "id"), str_field(cmd, "repo"),
            str_field(cmd, "ref"), str_field(cmd, "path"), str_field(cmd, "name"),
            str_field(cmd, "review"),
        ))

    async def delete_package(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Delete an installed extension or plugin.

        The confirmed trash button of a package in the Extensions or
        the Plugins tab.  The direct reply is the ``packageDelete``
        event of
        :func:`kiss.agents.sorcar.package_install.delete_reply`: ``ok``
        when the folder of the package ``name`` of ``kind`` was
        removed, with its skills, commands, sub-agents and MCP servers,
        else the ``message`` that says why not.  No list follows: the
        page asks for it.  A folder may take a while to remove, so the
        reply is produced by a background task.

        Args:
            cmd: The ``deletePackage`` command (``kind``, ``name``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "deletePackage", {}, package_install.delete_reply,
            str_field(cmd, "kind"), str_field(cmd, "name"),
        ))

    async def cron_action(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Apply a Schedule subpanel button to a cron job and send the fresh list.

        ``action`` is ``create`` (the header's ``+`` form: ``name``,
        ``schedule``, ``what`` and ``kind``, ``prompt`` or ``command``;
        no ``jobId``), or ``remove``, ``pause``, ``resume``, ``run_now``
        or ``update`` (with ``name``, ``schedule`` and ``what``) on the
        job ``jobId``, applied by
        :func:`kiss.agents.sorcar.cron_agent.apply_job_action`.  The
        direct reply is a ``cronJobs`` message (as for ``getCronJobs``)
        carrying the ``action``, the ``jobId`` it named, an ``error``
        text when it was refused and the command's ``generation`` (0
        when it had none), so the subpanel re-renders either way
        (closes its in-place form only when its own create or update
        went through, matched on the generation it stamped the save
        with, and re-arms a refused removal's Delete only on the reply
        naming that job).  A ``run_now`` is refused once the daemon is
        shutting down.

        Args:
            cmd: The ``cronAction`` command (``action``, optional
                ``jobId``, ``name``, ``schedule``, ``what``, ``kind``,
                ``generation``).
            ctx: The transport context of the current call.
        """
        if str(cmd["action"]) == "run_now" and self._backend._shutdown_initiated:
            # Shutdown admission gate, as a submit's: the scheduler's
            # stop ends the runs that are alive when it looks, once
            # (``cron_agent.stop_scheduler_thread``), and a run started
            # after that would outlive the daemon.
            error = "Server is shutting down; job not started."
        else:
            error = await asyncio.to_thread(
                cron_agent.apply_job_action,
                str(cmd["action"]), str(cmd.get("jobId") or ""), str(cmd.get("name") or ""),
                str(cmd.get("schedule") or ""), str(cmd.get("what") or ""),
                str(cmd.get("kind") or "prompt"),
            )
        jobs = await asyncio.to_thread(
            sidebar_panels.cron_jobs_report, access.visible_tasks_sql(access.viewer_of(cmd)),
        )
        await self._backend._reply_direct(
            ctx.endpoint,
            {
                "type": "cronJobs", "jobs": jobs, "action": str(cmd["action"]),
                "jobId": str(cmd.get("jobId") or ""), "error": error,
                "generation": request_generation(cmd),
            },
            "cronAction",
        )

    def _local_machine_address(self) -> tuple[str, int]:
        """Return the (ip, port) the local daemon is reached at: its first LAN IP, else loopback.

        Reads the config file (``_lan_urls`` checks for a password):
        call it off the event loop.
        """
        lan = self._backend._lan_urls()
        host = urlsplit(lan[0]).hostname if lan else "127.0.0.1"
        return host or "127.0.0.1", int(self._backend.port)

    async def get_machine_load(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send the asking client this machine's load over the last minutes.

        The Machines pane asks while a machine's row is unfolded: this
        daemon for its own machine, and for a registered one with
        ``machine``, which :meth:`dispatch` forwards to that machine's
        daemon (:func:`~kiss.server.sidebar_panels.machine_load_reply`).

        Args:
            cmd: The ``getMachineLoad`` command (no fields are used).
            ctx: The transport context of the current call; the
                ``machineLoad`` reply
                (:func:`~kiss.server.machine_load.load_reply`) goes to
                this sender only.
        """
        await self._backend._reply_direct(
            ctx.endpoint, machine_load.load_reply(), "getMachineLoad",
        )

    async def get_machines(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send a client the machines that its bottom strip's drop-down offers.

        The rows come from :func:`kiss.server.sidebar_panels.machines_report`
        (the local machine first, then every registered one with its
        reachability; ``refresh: true`` pings again).  The direct reply
        is ``{"type": "machines", "machines": [...], "action": "",
        "name": "", "error": ""}``, produced by a background task like
        ``appsStatus`` so the pings never hold up the connection's other
        commands.

        Args:
            cmd: The ``getMachines`` command (optional ``refresh``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(
            self._reply_machines(
                ctx.endpoint, bool(cmd.get("refresh")), "", "", "getMachines",
                generation=request_generation(cmd),
            )
        )

    async def _reply_machines(
        self, endpoint: Any, refresh: bool, action: str, error: str, command: str,
        name: str = "", generation: int = 0, info: str = "", ping: bool = True,
    ) -> None:
        """Ping (or read the cache) and send the ``machines`` reply.

        Args:
            endpoint: The requesting client's transport endpoint.
            refresh: Ping again even when the cache is fresh.
            action: The ``machineAction`` the reply answers (``""`` for a poll).
            error: The error text of that action when it was refused.
            command: The command being answered (for the reply log).
            name: The machine that action named (``""`` for a poll).
            generation: The command's, echoed when not 0
                (:func:`~kiss.server.commands.request_generation`).
            info: Plain-text summary of a successful ``add``, or the
                warning text for a ``remove`` whose peer did not
                confirm removal (``""`` otherwise).
            ping: False sends the registry as it is, without a ping
                (:meth:`_machines_event`): the reply leaves at once.
        """
        try:
            event = await self._listed_event(
                refresh, action, error, name, generation, info, ping,
            )
            await self._backend._reply_direct(endpoint, event, command)
        except Exception:  # noqa: BLE001 - a background task must not die silently
            logger.warning("%s reply failed", command, exc_info=True)

    def _machines_event(
        self, refresh: bool, action: str, error: str, name: str = "", generation: int = 0,
        info: str = "", ping: bool = True,
    ) -> dict[str, Any]:
        """Return the ``machines`` event (blocking: pings when asked to or the cache is stale).

        Args:
            refresh: Ping again even when the cache is fresh.
            action: The ``machineAction`` the event answers (``""`` otherwise).
            error: The error text of that action when it was refused.
            name: The machine that action named (``""`` otherwise): the
                subpanel re-arms a refused removal's Delete only on the
                reply naming that machine.
            generation: The answered command's, echoed when not 0; a
                push (:meth:`broadcast_machines`) carries none, so a
                machine link never takes one for its answer.
            info: Plain-text summary of a successful ``add``, or the
                warning text for a ``remove`` whose peer did not
                confirm removal (``""`` for a confirmed or keyless
                removal); the event includes ``info`` only when
                non-empty and omits it otherwise.
            ping: False lists the registry as it is, with what the last
                ping said of each machine and no new one
                (:func:`~kiss.server.sidebar_panels.machines_listing`):
                the event is there at once.
        """
        if ping:
            rows = sidebar_panels.machines_report(*self._local_machine_address(), refresh)
        else:
            rows = self._listing()
        event: dict[str, Any] = {
            "type": "machines", "machines": rows,
            "action": action, "name": name, "error": error,
        }
        if generation:
            event["generation"] = generation
        if info:
            event["info"] = info
        return event

    def _listing(self) -> list[dict[str, Any]]:
        """Return the rows of the registry as it is, without a ping (blocking)."""
        return sidebar_panels.machines_listing(*self._local_machine_address())

    async def _listed_event(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Return the event of :meth:`_machines_event`, listing the registry as it is right now.

        For the caller to send at once, with nothing awaited in
        between.  The registry file is looked at (its stamp) before
        the event is made and again, on the event loop, when it is
        there; one written meanwhile (the pings of a machine that does
        not answer last seconds) is listed again, without a ping.  An
        event made before a change is therefore never sent after one
        made after it (the registry watch's push), which would take
        the change off a page again.
        """
        stamp = file_stamp(machines.machines_file())
        event = await asyncio.to_thread(self._machines_event, *args, **kwargs)
        while (now := file_stamp(machines.machines_file())) != stamp:
            stamp = now
            event["machines"] = await asyncio.to_thread(self._listing)
        return event

    async def broadcast_machines(self) -> None:
        """Push a fresh ``machines`` reply (pinged anew) to the owner's peers.

        Called by the backend when ``machines.json`` changed under the
        daemon (a ``/machine add`` task or the CLI registered or removed
        a machine), so the owner's browsers and local clients, the
        daemon links and streams that are the owner's (no guest's
        session token and no machine's key admitted them), and the
        streams of registered machines that stand for the owner get
        the new list at once
        instead of at their next poll (guest browsers do not receive
        ``machines`` broadcasts).  The reply's ``action`` is ``""`` as
        for a poll.
        """
        self._backend._printer.broadcast(await self._listed_event(True, "", ""))

    async def broadcast_machine_listing(self) -> None:
        """Push the registry as it is, without a ping, to those :meth:`broadcast_machines` tells.

        Sent by the backend when the pings of a changed registry take
        longer than ``web_server.MACHINES_LISTING_GRACE_SECONDS``
        (a machine that does not answer keeps its ping for the link's
        whole budget): the drop-down of every page lists a machine that
        was added, and drops one that was removed, without waiting for
        them.  A machine not pinged yet has the status ``checking``;
        the pinged list follows.
        """
        self._backend._printer.broadcast(await self._listed_event(False, "", "", ping=False))

    async def machine_action(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Add, remove or reboot a machine and send the fresh list.

        ``add`` and ``remove`` are applied by
        :func:`kiss.server.sidebar_panels.machine_action`; the direct
        reply is a ``machines`` message (as for ``getMachines``,
        pinged anew) carrying the ``action`` and an ``error`` text when
        it was refused.  Produced by a background task like
        ``getMachines``: an ``add`` of an unreachable host runs its
        handshakes to their timeouts, which must not hold up the
        connection's ``submit``, ``stop`` or ``ping``.

        A ``reboot`` restarts the operating system of the machine
        ``name``: a registered machine's daemon is asked over its
        link and told who asks (it restarts for its own owner alone),
        and ``""`` or this machine's own name mean this machine
        (:meth:`_reply_reboot`).  It is answered with a ``machines``
        message whose ``info`` says the machine is rebooting, before
        the command runs, and with a second one when the command
        failed, whose ``error`` is what the command wrote (the daemon
        that reboots sends the second one whenever its command
        ended).  These carry the registry without a new ping.

        Args:
            cmd: The ``machineAction`` command (``action``: ``add``,
                ``remove`` or ``reboot``; ``name``;
                optional ``address`` and ``machinePassword`` for
                ``add``, the machine's own password travelling under
                that name because the frame's ``password`` is this
                daemon's credential; optional ``fingerprint`` and
                ``address`` for ``remove`` and ``reboot``, those the page
                listed for ``name``: the action is refused when
                another machine has the name by now,
                :func:`~kiss.agents.sorcar.machines.not_the_machine`).  The
                reply includes ``info`` on a successful ``add`` (what
                it did), on a ``reboot`` (that the machine is rebooting)
                and on a
                ``remove`` whose peer did not confirm removal (no URL,
                unreachable, lost reply, or peer error, warning that
                it may still have this machine registered and to
                remove this machine there too); a confirmed or keyless
                ``remove`` omits ``info`` from the reply.
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_machine_action(ctx.endpoint, cmd))

    async def machine_introduce(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Register the machines that a linked machine introduces to this one.

        When a machine adds another one
        (:func:`kiss.agents.sorcar.machines.add_and_introduce`), it
        sends the new machine's card to its other surviving keyed peers
        that have a URL (excluding replaced entries of the same name or
        key, and queuing offline or URL-less peers), so each admits the
        new one's links and can dial it when its card has a reachable
        URL.  Taken from the link of a registered machine only, as
        that daemon's own business, whoever owns it (``daemonsOwn``,
        :meth:`_stamp_sender`): a page cannot register a machine this
        way, and the machines of two owners that know each other learn
        of each other's new machines.  The direct reply is
        ``{"type": "machineIntroduced", "added": [the names the new
        machines got here], "error": "", "generation": <command
        generation or 0>}``.
        When a card is malformed or the registry has no room for the new
        machines, ``error`` is set, nothing is written, and no list is
        broadcast; whenever ``machines.json`` actually changes, the
        registry watcher pushes the fresh ``machines`` list to the
        owner's browsers and local clients, the daemon links and
        streams that are the owner's (no guest's session token and no
        machine's key admitted them), and the streams of registered
        machines that stand for the owner (excluding guest browsers).

        A machine that added this one, and found that this one has
        machines of its own, sends its card and the cards of its
        machines with ``spread``, the keys of those machines of this
        one (:func:`kiss.agents.sorcar.machines._join`): each of
        them is owed the cards as well, its own apart.  They are
        queued for it with the registration, and each one that
        answers is told once the reply is sent
        (:meth:`_reply_introduction`); one that does not keeps them
        queued (:func:`kiss.agents.sorcar.machines.queued_introductions`).
        The reply says that the cards were queued, not that the
        machines have them.

        Args:
            cmd: The ``machineIntroduce`` command (``cards``: a list of
                card objects requiring ``"key"`` with optional
                ``"name"``, ``"url"``, and ``"cert"``; missing
                ``"name"`` defaults to ``"machine"`` and missing
                ``"url"`` or ``"cert"`` defaults to ``""``, see
                :func:`~kiss.agents.sorcar.machines.checked_card`;
                optional ``spread``: the keys of the machines
                registered here that are told the cards as well).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_introduction(
            ctx.endpoint, cmd, ctx.conn_state.get("machineKey", ""),
        ))

    async def _reply_introduction(self, endpoint: Any, cmd: dict[str, Any], key: str) -> None:
        """Answer the ``machineIntroduce`` *cmd* that the link of *key* sent; tell the cards on.

        The machines that a ``spread`` owes the cards are dialled
        after the reply, which the sender waits for, and on a thread:
        a machine that is down answers no dial for seconds
        (:func:`kiss.agents.sorcar.machines.tell_owed`).  Not for a
        sender that is no linked machine, which is refused.

        Args:
            endpoint: The sender's transport endpoint.
            cmd: The command (:meth:`machine_introduce`).
            key: The key the sender's link was admitted with; empty
                for a sender that is no linked machine.
        """
        spread = cmd.get("spread", [])
        await self._reply_from_thread(
            endpoint, "machineIntroduce", {"generation": request_generation(cmd)},
            _introduced, key, cmd["cards"], spread,
        )
        if key and spread:
            await asyncio.to_thread(machines.tell_owed)

    async def machine_forget(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Remove the registered machine whose link sent the command: it removed this one.

        The other half of a removal
        (:func:`kiss.agents.sorcar.machines.remove_and_tell`): the entry
        of the key the link was admitted with goes, so neither machine
        admits the other any more.  The direct reply is ``{"type":
        "machineForgotten", "name": <removed machine's name, or "" if
        the key was already absent or refused>, "error": <"" on success
        or already-absent key, else the refusal/error message>,
        "generation": <command generation or 0>}``; when a registered
        machine was removed, its connections are closed once the
        registry is read again.

        Args:
            cmd: The ``machineForget`` command.
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "machineForget", {"generation": request_generation(cmd)},
            _forgotten, ctx.conn_state.get("machineKey", ""),
        ))

    @asynccontextmanager
    async def _machine_lock(self, machine: str) -> AsyncIterator[None]:
        """Hold the lock that serialises the round trips to *machine*.

        The lock (``_machine_locks``, made on first use) is dropped with
        its last user: an ``asyncio.Lock`` does not tell whether anyone
        waits for it, so its users are counted beside it.

        Args:
            machine: The machine name the request names (as sent).
        """
        self._machine_lock_users[machine] += 1
        try:
            async with self._machine_locks.setdefault(machine, asyncio.Lock()):
                yield
        finally:
            self._machine_lock_users[machine] -= 1
            if not self._machine_lock_users[machine]:
                del self._machine_lock_users[machine]
                del self._machine_locks[machine]

    async def _reply_machine_action(self, endpoint: Any, cmd: dict[str, Any]) -> None:
        """Apply the ``machineAction`` *cmd* and send the fresh ``machines`` reply to *endpoint*.

        An exception the action lets through (``machine_action`` turns
        only ``MachineError`` into its error text) becomes the reply's
        ``error`` instead of killing this background task unanswered.
        The reply goes out under the machine's lock too: a request for
        that machine queued behind the action (its work dirs) must not
        be answered while the reply still pings the machines.
        """
        action = str(cmd["action"])
        name = str(cmd["name"])
        address = str(cmd.get("address") or "")
        fingerprint = str(cmd.get("fingerprint") or "")
        if action == "reboot":
            await self._reply_reboot(
                endpoint, name, request_generation(cmd), fingerprint, address,
                {"user": cmd["user"], "isOwner": cmd["isOwner"]},
            )
            return
        # An ``add`` without a name registers the address's host.
        machine = name.strip() or default_name(address)
        async with self._machine_lock(machine):
            try:
                error, info = await asyncio.to_thread(
                    sidebar_panels.machine_action,
                    action, name, address, str(cmd.get("machinePassword") or ""), fingerprint,
                )
            except Exception as exc:  # noqa: BLE001 - a background task must not die silently
                logger.warning("machineAction %s failed", action, exc_info=True)
                error, info = str(exc) or type(exc).__name__, ""
            await self._reply_machines(
                endpoint, True, action, error, "machineAction", name, request_generation(cmd),
                info,
            )

    async def _reply_reboot(
        self, endpoint: Any, name: str, generation: int, fingerprint: str, address: str,
        asker: dict[str, Any],
    ) -> None:
        """Restart the machine *name* and answer *endpoint* with ``machines`` events as it goes.

        A registered machine is asked over its link and told who asks
        (:func:`~kiss.server.machine_reboot.reboot_registered_machine`):
        it restarts for its own owner alone.  The page is told that it
        is rebooting, or why not, and then only of a command that
        failed there.  One that is not the machine the page listed
        under the name is not asked
        (:func:`~kiss.agents.sorcar.machines.not_the_machine`).
        Nothing (``""``) and this machine's own name mean this machine
        (:meth:`_reboot_this_machine`).  The name this machine shares
        with a registered one (``add`` refuses such a name given, takes
        it as the default of an address, and took it in older versions)
        restarts neither: it is this machine's by the contract and the
        other's in the list of the page, and a restart is not guessed.
        The Machines pane names this machine by nothing, so its row of
        this machine restarts it all the same.  Nor does this machine
        restart for its own name said with what a page listed under
        it (a fingerprint or an address): that names the registered
        machine, and when that one is gone by now, the restart
        confirmed for it is no other machine's.  A machine is asked
        only for one who is still connected once it is reached: a page
        that hung up meanwhile said that its request was lost, and
        could not be told of the restart.  The answers carry the
        registry as it is, without a ping: they are not held up by a
        machine that does not answer.

        Args:
            endpoint: The requesting client's transport endpoint.
            name: The machine the ``machineAction`` named.
            generation: The command's, echoed in every answer.
            fingerprint: The one the page listed for a registered
                machine *name*; empty when the command has none.
            address: The address the page listed for it, likewise.
            asker: Whose command it is, as it was stamped (``user``
                and ``isOwner``): what a registered machine is told.
        """
        named = name.strip()
        host = local_machine_name()
        machine = await asyncio.to_thread(registered_machine, named)
        if machine is None:
            if not named or (named == host and not fingerprint and not address):
                await self._reboot_this_machine(endpoint, name, generation)
                return
            answers = iter([(f"no machine named {named!r}", "")])
        elif named == host:
            answers = iter([(machine_reboot.TWO_MACHINES.format(name=named), "")])
        elif refusal := machines.not_the_machine(machine, fingerprint, address):
            answers = iter([(refusal, "")])
        else:
            answers = machine_reboot.reboot_registered_machine(
                machine, functools.partial(self._backend._printer.is_connected, endpoint), asker,
            )
        while (answer := await asyncio.to_thread(next, answers, None)) is not None:
            await self._reply_machines(
                endpoint, False, "reboot", answer[0], "machineAction", name, generation,
                answer[1], ping=False,
            )

    async def _reboot_this_machine(self, endpoint: Any, name: str, generation: int) -> None:
        """Answer that this machine is rebooting, restart it, and answer how the command ended.

        The first answer leaves before the command runs
        (:data:`~kiss.server.machine_reboot.REBOOT_DELAY_SECONDS`
        earlier): the command takes this daemon down with the machine.
        The machine restarts only for one it could tell: when the
        answer cannot be made (the exception is this task's end) or
        whoever asked is gone once it was written
        (:meth:`~kiss.server.web_server.WebPrinter.is_connected`),
        nothing is run, since that page said its request was lost and
        would ask again.  One who hangs up after the answer was told,
        and the machine restarts.  The second answer says how the
        command ended: its ``error`` is what a command that failed
        wrote (no permission to restart).  A daemon that asked for
        another machine's user
        (:func:`~kiss.server.machine_reboot.reboot_registered_machine`)
        stops listening at it.
        """
        rebooting = f"{local_machine_name()} is rebooting."
        event = await self._listed_event(
            False, "reboot", "", name, generation, rebooting, False,
        )
        await self._backend._reply_direct(endpoint, event, "machineAction")
        if not self._backend._printer.is_connected(endpoint):
            logger.warning("Not rebooting: whoever asked hung up before the answer")
            return
        await asyncio.sleep(machine_reboot.REBOOT_DELAY_SECONDS)
        error = await asyncio.to_thread(machine_reboot.reboot)
        if error:
            error, rebooting = f"The reboot command failed: {error}", ""
        await self._reply_machines(
            endpoint, False, "reboot", error, "machineAction", name, generation, rebooting,
            ping=False,
        )

    async def get_machine_work_dirs(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send a client the working directories of a registered machine.

        The bottom strip's WORKDIR drop-down of a tab bound to a machine
        lists that machine's directories: its daemon's working
        directory and the directories selected there so far; the
        Task Info line shows the directory and the machine's default
        task budget for a chat headed there whose task has no settings
        yet.  The direct reply is ``{"type": "machineWorkDirs",
        "machine": <name>, "workDir": <dir>, "recentWorkDirs":
        [{"path", "ts"}, ...], "maxBudget": <number or null>, "error":
        ""}`` from :func:`kiss.server.sidebar_panels.machine_work_dirs`
        (an unreachable or unknown machine answers with ``error``).
        The machine round trip runs in a background task so it never
        holds up the connection's other commands.

        Args:
            cmd: The ``getMachineWorkDirs`` command (``machine``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_machine_work_dirs(
            ctx.endpoint, str(cmd["machine"]), None, "getMachineWorkDirs",
        ))

    async def _reply_machine_work_dirs(
        self, endpoint: Any, machine: str, work_dir: str | None, command: str,
        token: Any = None,
    ) -> None:
        """Send *endpoint* the ``machineWorkDirs`` of *machine* (after adopting *work_dir* there).

        Args:
            endpoint: The requesting client's transport endpoint.
            machine: The registered machine's name.
            work_dir: The directory the machine's daemon adopts first,
                or ``None`` to only read; the reply is then stamped
                ``set: true``.
            command: The command being answered (for the reply log).
            token: The ``token`` of a ``setWorkDir``, echoed in its
                reply so that the client can tell it from the reply to
                another pick or to a read.
        """
        try:
            async with self._machine_lock(machine):
                if work_dir is None:
                    reply = await asyncio.to_thread(sidebar_panels.machine_work_dirs, machine)
                else:
                    reply = await asyncio.to_thread(
                        sidebar_panels.machine_work_dirs, machine, work_dir,
                    )
                    reply["set"] = True
                    reply["token"] = token
                await self._backend._reply_direct(
                    endpoint, {"type": "machineWorkDirs", **reply}, command,
                )
        except Exception:  # noqa: BLE001 - a background task must not die silently
            logger.warning("%s reply failed", command, exc_info=True)

    async def set_work_dir(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Make ``workDir`` the global working directory -- here or on a machine.

        Without ``machine`` the backend adopts the directory
        (``_cmd_set_work_dir``: persisted, ``workDirChanged``
        broadcast).  With ``machine`` (the bottom strip's pick for a tab
        bound to that machine) the directory is one of the machine's:
        its daemon adopts it, and the direct reply is the machine's
        fresh ``machineWorkDirs`` (as for ``getMachineWorkDirs``, with
        ``set: true`` and the command's ``token``; ``error`` names a
        machine that could not be reached) -- this daemon's own working
        directory is untouched.

        Args:
            cmd: The ``setWorkDir`` command (``workDir``; optional
                ``machine`` and ``token``).
            ctx: The transport context of the current call.
        """
        machine = str(cmd.get("machine") or "")
        if not machine:
            await self.forward(cmd, ctx)
            return
        self._spawn_reply(self._reply_machine_work_dirs(
            ctx.endpoint, machine, str(cmd["workDir"]), "setWorkDir", cmd.get("token"),
        ))

    async def get_spend_report(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send a client the task history's spend for its Spend subpanel.

        The right sidebar's "Spend" subpanel polls this command for its
        all-time totals, daily cost heatmap and
        cost-by-model bars.  The direct reply is ``{"type":
        "spendReport", ...}`` carrying the ``total``, ``days``,
        ``totalByModel`` and ``daysByModel`` fields of
        :func:`kiss.server.sidebar_panels.spend_report`.

        The spend is the sender's own: that of the tasks they started,
        in whoever's chat, and of nobody else's
        (:func:`access.own_rows_sql <kiss.server.access.own_rows_sql>`).

        Args:
            cmd: The ``getSpendReport`` command (no fields).
            ctx: The transport context of the current call.
        """
        from kiss.agents.sorcar.machines import load_machines
        from kiss.server.task_update import start_remote_usage_sync

        viewer = access.viewer_of(cmd)
        if viewer.owner:
            # Charge the late spend of sub-agents run on other machines in the
            # background, as a CHATS refresh does: the panel's next poll shows
            # it.  The registered machines are the owner's, so is that spend.
            start_remote_usage_sync(
                self._backend._printer, await asyncio.to_thread(load_machines),
            )
        report = await asyncio.to_thread(
            sidebar_panels.spend_report, access.own_rows_sql(viewer),
        )
        await self._backend._reply_direct(
            ctx.endpoint, {"type": "spendReport", **report}, "getSpendReport"
        )

    async def get_recommendations(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send a client the suggested tasks for its Recommendations subpanel.

        The right sidebar's "Recommendations" subpanel polls this
        command for the tasks the last ``/recommendations`` run
        suggested that the user has not run.  The
        direct reply is ``{"type": "recommendations", "generatedAt":
        ms, "tasks": [...]}`` from
        :func:`kiss.server.sidebar_panels.recommendations_report`.

        Args:
            cmd: The ``getRecommendations`` command (no fields).
            ctx: The transport context of the current call.
        """
        report = await asyncio.to_thread(sidebar_panels.recommendations_report)
        await self._backend._reply_direct(
            ctx.endpoint, {"type": "recommendations", **report}, "getRecommendations"
        )

    async def recommendation_clicked(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Record that the user opened a suggestion of the Recommendations subpanel.

        The page sends the command when a row is clicked; the next
        ``/recommendations`` run reads the recorded clicks and suggests
        more of what the user opens
        (:func:`kiss.server.sidebar_panels.recommendation_clicked`).
        There is no reply.

        Args:
            cmd: The ``recommendationClicked`` command: ``task`` (the
                sentence), ``position`` (its place in the list on
                show, from 1) and ``shown`` (that list's length).
            ctx: The transport context of the current call.
        """
        await asyncio.to_thread(sidebar_panels.recommendation_clicked, cmd)

    async def recommendation_seen(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Delete a suggestion the card of the Recommendations subpanel has shown.

        The page sends the command for the row that was on show one
        turn of the card before the turn that just ended; the
        suggestion leaves the stored list
        (:func:`kiss.server.sidebar_panels.recommendation_seen`).
        There is no reply.

        Args:
            cmd: The ``recommendationSeen`` command: ``task`` (the sentence).
            ctx: The transport context of the current call.
        """
        await asyncio.to_thread(sidebar_panels.recommendation_seen, cmd)

    async def list_dir(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """List a directory for the remote webapp's Explorer view.

        The remote webapp's task-history panel carries an activity bar
        whose Explorer view browses the workspace: opening
        the view lists the work dir, expanding a folder lists that
        folder, and clicking a file goes through ``openFile``.  The
        reply is a ``dirListing`` event sent to the requester only.
        ``sort`` is the order the folder's context menu ("Sort") picked
        (:data:`kiss.server.explorer.DIR_SORT_ORDERS`).

        With ``machine`` (the Explorer, folder picker and the pick
        check of the bottom strip's WORKDIR drop-down of a tab bound to
        that machine) the listing is the machine's, from its daemon:
        :meth:`dispatch` forwards it, ``sort`` included, before this
        handler runs
        (:data:`kiss.server.sidebar_panels.MACHINE_WORKSPACE_REPLIES`).

        Args:
            cmd: The ``listDir`` command (optional ``path``,
                ``workDir``, ``tabId``, ``token``, ``sort``,
                ``machine``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_list_dir(cmd, ctx.endpoint)

    # The remote webapp's terminal tabs (``kiss.server.terminal_tab``):
    # a shell on the daemon's machine, owned by the connection that
    # opened it.  The ``tab_id`` is the terminal tab, never a chat.

    async def terminal_open(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Start (or re-attach) the shell of a terminal tab.

        Args:
            cmd: The ``terminalOpen`` command (``tab_id``; optional
                ``cols``, ``rows``, ``workDir``).
            ctx: The transport context of the current call.
        """
        if ctx.conn_state.get("authKind") == "loopback" and not str_field(cmd, "machine"):
            # A token-less loopback client holds no local privileges: no
            # unsandboxed shell running as the daemon's OS user.
            await self._backend._reply_direct(
                ctx.endpoint,
                {
                    "type": "terminalError",
                    "tab_id": str(cmd["tab_id"]),
                    "text": "Local terminals require the local token or password.",
                },
                "terminalOpen",
            )
            return
        # Off the event loop: opening forks the shell (a fork of the
        # whole daemon process), during which nothing else would be
        # served — no fan-out to any connection, no other dispatch.
        await asyncio.to_thread(
            self._backend._agent_server.terminals.open,
            str(cmd["tab_id"]),
            ctx.conn_state["conn_id"],
            self._backend._cmd_work_dir(cmd),
            cmd.get("cols"),
            cmd.get("rows"),
        )

    async def terminal_input(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Write the keystrokes of a terminal tab to its shell.

        Args:
            cmd: The ``terminalInput`` command (``tab_id``, ``data``).
            ctx: The transport context of the current call.
        """
        self._backend._agent_server.terminals.input(
            str(cmd["tab_id"]), ctx.conn_state["conn_id"], cmd["data"],
        )

    async def terminal_resize(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Resize the pty of a terminal tab.

        Args:
            cmd: The ``terminalResize`` command (``tab_id``, ``cols``,
                ``rows``).
            ctx: The transport context of the current call.
        """
        self._backend._agent_server.terminals.resize(
            str(cmd["tab_id"]), ctx.conn_state["conn_id"], cmd["cols"], cmd["rows"],
        )

    async def terminal_close(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Hang up the shell of a closed terminal tab.

        Args:
            cmd: The ``terminalClose`` command (``tab_id``).
            ctx: The transport context of the current call.
        """
        self._backend._agent_server.terminals.close(
            str(cmd["tab_id"]), ctx.conn_state["conn_id"],
        )

    async def git_status(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Report working-tree changes for the remote Source Control view.

        The activity bar's Source Control view lists the repository's
        staged, unstaged and untracked changes (VS Code's "Changes"
        section) from this command's ``gitStatus`` reply, sent to the
        requester only.

        Args:
            cmd: The ``gitStatus`` command (optional ``workDir``,
                ``tabId``, ``token``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_git_status(cmd, ctx.endpoint)

    async def git_log(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Report recent commits for the remote Source Control graph.

        The activity bar's Source Control view draws a commit graph
        (VS Code's "Graph" section) with each commit's modified files
        from this command's ``gitLog`` reply, sent to the requester
        only.

        Args:
            cmd: The ``gitLog`` command (optional ``workDir``,
                ``tabId``, ``token``, ``limit``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_git_log(cmd, ctx.endpoint)

    async def git_show(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Serve a commit's patch / a file at a commit / a revision diff.

        The remote Source Control graph's commit context menu ("Open
        Changes", "Open File", "Compare with...") reads its text from
        this command's ``gitShow`` reply, sent to the requester only.

        Args:
            cmd: The ``gitShow`` command (``sha``, optional ``path``,
                ``base``, ``mode``, ``workDir``, ``tabId``, ``token``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_git_show(cmd, ctx.endpoint)

    async def git_action(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Run a commit context-menu git action for the remote graph.

        "Checkout (Detached)", "Create Branch...", "Create Tag..." and
        "Cherry Pick" of the remote Source Control graph's commit menu
        each send one ``gitAction``; the outcome comes back as a
        ``gitActionResult`` to the requester only.

        Args:
            cmd: The ``gitAction`` command (``action``, ``sha``,
                optional ``name``, ``message``, ``workDir``, ``tabId``,
                ``token``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_git_action(cmd, ctx.endpoint)

    async def fs_action(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Run an Explorer context-menu file action for the remote webapp.

        New File..., New Folder..., Rename..., Delete, Paste, Find in
        Folder... and Compare Selected of the remote Explorer's context
        menu each send one ``fsAction``; the outcome comes back as an
        ``fsResult`` to the requester only.

        Args:
            cmd: The ``fsAction`` command (``action``, ``path``,
                optional ``dest``, ``name``, ``query``, ``overwrite``,
                ``workDir``, ``tabId``, ``token``).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_fs_action(cmd, ctx.endpoint)

    async def share_chat(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Write a chat page's transcript as a standalone HTML page.

        The chat page serialized the highlighted tab's static task
        panel and event panels (its ``shareChat`` command carries the
        markup) and asks the daemon to save them as
        ``reports/chat-<title-slug>-<chatId>.html`` under the tab's work
        dir.  The reply is a direct ``share_done`` event to the
        requester.

        Args:
            cmd: The ``shareChat`` command (``chatId``, ``html``,
                optional ``title``, ``workDir``, ``tabId`` and
                ``token``, echoed in the reply).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_share_chat(cmd, ctx.endpoint)

    async def share_chat_tasks(
        self, cmd: dict[str, Any], ctx: ApiContext,
    ) -> None:
        """Send the requester every task of a chat for a share export.

        The chat page's share button exports the whole chat, but
        after a reload its DOM holds only one task's transcript — the
        daemon's session replay repaints a single task.  This command
        returns the persisted transcripts of ALL of the chat's tasks
        (oldest first) as a direct ``share_tasks`` reply; the page
        replays them into detached containers, splices in the live DOM
        for the on-screen task, and sends the assembled page back via
        ``shareChat``.  A tab bound to a machine stamps the command
        ``machine``: that machine's history answers it
        (:func:`~kiss.server.sidebar_panels.machine_share_tasks_reply`,
        in the background), never this handler.

        Args:
            cmd: The ``shareChatTasks`` command (``chatId``, optional
                ``tabId``, optional ``taskId`` — a sub-agent tab's
                share narrows the reply to that one task and its
                sub-agents — and optional ``token``, echoed in the
                reply).
            ctx: The transport context of the current call.
        """
        await self._backend._handle_share_chat_tasks(cmd, ctx.endpoint)

    async def get_history(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Answer a CHATS panel page in the background, in the connection's order.

        The page merges every registered machine's history
        (:func:`kiss.agents.sorcar.machines.merged_history`): a second
        or more over the machines' links, up to their timeout when one
        is down.  Each connection's commands are dispatched one at a
        time, so producing it inline would hold up a ``submit`` or
        ``stop`` sent right after it, and the page would itself wait
        behind the slow forwards in front of it (a transcript's
        ``checkPaths`` on a remote machine, a panel poll).  The
        connection's pages are answered in the order they were asked
        for: a later page of a view extends the earlier one.

        Args:
            cmd: The ``getHistory`` command.
            ctx: The transport context of the current call.
        """
        conn_id = ctx.conn_state["conn_id"]
        # The backend says when the page starts to wait for the machines.
        self._backend._agent_server.history_fanout_started = self._history_fanout_started
        asks = self._history_asks_machines.get(conn_id, asyncio.Event())
        page = self._spawn_after(self._pending_history, conn_id, self._history_page(cmd, asks))
        if page is not None:
            self._history_asks_machines[conn_id] = asks
            # After ``_forget_pending``: a cancelled page that never ran
            # is forgotten too.
            page.add_done_callback(functools.partial(self._forget_history_asks, conn_id))

    async def voice_transcribe(
        self, cmd: dict[str, Any], ctx: ApiContext,
    ) -> None:
        """Transcribe what a browser's microphone recorded.

        The chat page heard the "Hey Sorcar" wake word and captured the
        utterance that followed, or one of its mics recorded speech to
        type.  The words are written down in the language they were
        said in (:func:`kiss.server.dictation.transcribe_command`; for a
        mic, :func:`kiss.server.dictation.transcribe`) and answered
        with the ``voiceSpeech`` message ``voice.js`` handles.  The
        transcription is a network round-trip (and, on first use, the
        speaker model's download), so it runs in the background: a
        ``stop`` or ``submit`` the page sends meanwhile is not held up
        behind it.  The page's dictations are answered in the order
        they were sent, though: ``voice.js`` pairs a ``voiceSpeech``
        that carries no ``round`` tag with the oldest of its
        outstanding rounds (the conversation the words were spoken
        into), so a short dictation answered before a longer earlier
        one would put each transcript into the other's conversation.

        Args:
            cmd: The ``voiceTranscribe`` command carrying the audio.
            ctx: The transport context of the current call.
        """
        self._spawn_after(
            self._pending_voice, ctx.conn_state["conn_id"],
            self._backend._handle_voice_transcribe(cmd, ctx.endpoint),
        )

    async def voice_stream(
        self, cmd: dict[str, Any], ctx: ApiContext,
    ) -> None:
        """Take a piece of the utterance a browser's composer mic is recording.

        The page sends the audio of a dictated utterance as it records
        it, ahead of the ``voiceTranscribe`` that carries it whole, so
        that the transcription can start early and the words can be
        shown while they are spoken
        (:mod:`kiss.server.dictation`).  The pieces are taken in the
        order they were sent, at once: they are audio to keep, and
        nothing here waits for a network.

        Args:
            cmd: The ``voiceStream`` command carrying the audio.
            ctx: The transport context of the current call.
        """
        self._backend._handle_voice_stream(cmd, ctx.endpoint)

    async def active_tasks_query(
        self, cmd: dict[str, Any], ctx: ApiContext,
    ) -> None:
        """Report in-flight agent tasks back to the requesting client.

        Args:
            cmd: The ``activeTasksQuery`` command; its ``holdSeconds``
                has an idle daemon admit no new task for that long, for
                the restart the asking installer makes next.
            ctx: The transport context of the current call.
        """
        await self._backend._handle_active_tasks_query(ctx.endpoint, cmd.get("holdSeconds"))

    async def get_welcome_info(
        self, cmd: dict[str, Any], ctx: ApiContext,
    ) -> None:
        """Send the welcome-screen info (the active remote URL) to the asking client.

        Args:
            cmd: The ``getWelcomeInfo`` command (unused).
            ctx: The transport context of the current call (its
                connection id addresses the reply).
        """
        await self._backend._send_welcome_info(ctx.conn_state["conn_id"])

    async def get_brand_logos(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Send the welcome pictures of the brand installed on this machine to the asking client.

        The welcome screen of a chat whose tasks run on a registered
        machine shows that machine's brand: the page's request is
        stamped ``machine`` and never reaches this handler on its own
        daemon, :meth:`dispatch` forwards it to the machine's, which
        answers here (:func:`~kiss.server.sidebar_panels.machine_brand_logos_reply`).

        Args:
            cmd: The ``getBrandLogos`` command (no fields are used).
            ctx: The transport context of the current call; the
                ``brandLogos`` reply (``logo``, ``logoDark``: ``data:``
                URLs) goes to this sender only.
        """
        logos = await asyncio.to_thread(machine_brand.brand_logos)
        await self._backend._reply_direct(
            ctx.endpoint, {"type": "brandLogos", **logos}, "getBrandLogos",
        )

    async def get_tunnel_status(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Tell the Settings sheet how this machine is reached from the Internet.

        Answers the "Access my machine from the Internet" subpanel with
        the ``tunnelStatus`` event of
        :meth:`RemoteAccessServer._tunnel_status
        <kiss.server.web_server.RemoteAccessServer._tunnel_status>`: the
        tunneling modes on offer, the one in force, its public URL and,
        where the installation has one, the tunnel server's sign-in.
        The sheet polls it while a tunnel starts or a sign-in waits, so
        the reply is produced by a background task.  Like every
        ``tunnelStatus``, it repeats the command's ``generation`` (0
        when it carries none): the sheet stamps its poll's questions,
        and takes only the answer to one of them for the outcome of a
        sign-in, not a status that was on its way before.

        Args:
            cmd: The ``getTunnelStatus`` command (optional
                ``generation``).
            ctx: The transport context of the current call; the reply
                goes to this sender only.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "getTunnelStatus", {"generation": request_generation(cmd)},
            self._backend._tunnel_status,
        ))

    async def set_tunnel_mode(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Switch this machine to the tunneling mode picked in the Settings sheet.

        The mode is stored and the running tunnel replaced at once
        (:meth:`RemoteAccessServer._set_tunnel_mode
        <kiss.server.web_server.RemoteAccessServer._set_tunnel_mode>`);
        every page then receives the ``remote_url`` events of the new
        tunnel.  The direct reply is the ``tunnelStatus`` after the
        change, with the ``error`` when the mode was refused.  The
        change is made in the background, so it holds up none of the
        sender's later commands, and after the connection's earlier
        one: of two modes picked in quick succession the second is
        the one kept (each on a thread of its own, the first could be
        stored last).  A sign-out sent before it is such an earlier
        change (:meth:`tunnel_logout`).

        Args:
            cmd: The ``setTunnelMode`` command (``mode``: the id of one
                of the status's ``modes``; for the named Cloudflare
                tunnel also ``token`` and ``url``, its token and its
                public address, each optional once one is stored; for
                the free Cloudflare tunnel ``passwordOnly``, true when
                its owner turns it on without a sign-in, to be reached
                with the remote password alone, and then optionally
                ``remotePassword``, the remote password it is turned
                on for (the one in the sheet's box, which the sheet
                saved just before when it was typed there): the choice
                is refused when another one is stored, as after a save
                that failed or a change made elsewhere).
            ctx: The transport context of the current call.
        """
        remote_password = cmd.get("remotePassword")
        self._spawn_after(self._pending_modes, (cmd["connId"], ""), self._reply_from_thread(
            ctx.endpoint, "setTunnelMode", {"generation": request_generation(cmd)},
            self._backend._set_tunnel_mode,
            str_field(cmd, "mode"), str_field(cmd, "token"), str_field(cmd, "url"),
            cmd.get("passwordOnly") is True,
            remote_password if isinstance(remote_password, str) else None,
        ))

    async def tunnel_logout(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Sign the Settings sheet's user out of the tunnel server.

        The sheet's "Stop" as well, of a free Cloudflare tunnel that
        runs on the remote password alone: that choice is taken back
        with the sign-in.  The machine then runs no tunnel until
        somebody signs in again or its owner turns that tunnel on
        again (:meth:`RemoteAccessServer._tunnel_logout
        <kiss.server.web_server.RemoteAccessServer._tunnel_logout>`);
        every page receives the ``remote_url`` event that withdraws
        the public address.  The direct reply is the ``tunnelStatus``
        after the sign-out.  It takes its turn among the connection's
        mode picks as well as among its cancels (:meth:`set_tunnel_mode`,
        :meth:`cancel_tunnel_login`): a "Stop" that follows the choice
        of that free tunnel is taken up after it, and is the one kept.

        Args:
            cmd: The ``tunnelLogout`` command (no fields are used).
            ctx: The transport context of the current call.
        """
        self._spawn_after(
            self._pending_logins, (cmd["connId"], ""), self._reply_from_thread(
                ctx.endpoint, "tunnelLogout", {"generation": request_generation(cmd)},
                self._backend._tunnel_logout,
            ),
            also=self._pending_modes,
        )

    async def cancel_tunnel_login(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Abandon the sign-in to the tunnel server that waits for the Settings sheet's user.

        The Cancel of the card that shows the sign-in's page and code:
        the client that waits for the approval is stopped
        (:meth:`RemoteAccessServer._cancel_tunnel_login
        <kiss.server.web_server.RemoteAccessServer._cancel_tunnel_login>`),
        so the code signs nobody in any more.  The direct reply is the
        ``tunnelStatus`` after that, in which no sign-in waits.

        Args:
            cmd: The ``cancelTunnelLogin`` command (no fields are used).
            ctx: The transport context of the current call.
        """
        self._spawn_after(self._pending_logins, (cmd["connId"], ""), self._reply_from_thread(
            ctx.endpoint, "cancelTunnelLogin", {"generation": request_generation(cmd)},
            self._backend._cancel_tunnel_login,
        ))

    async def start_tunnel_login(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Sign the Settings sheet's user in to the tunnel server.

        The direct reply is the ``tunnelLogin`` event of
        :meth:`RemoteAccessServer._start_tunnel_login
        <kiss.server.web_server.RemoteAccessServer._start_tunnel_login>`:
        the private browser link, a legacy device prompt (the page and
        the one-time code the user approves the sign-in with) or the
        ``error``.  It goes to this sender only: whoever reads the link
        or the code can approve the sign-in with an account of their
        own.  The server's client may take a minute to start, so the
        reply is produced by a background task; the sheet then polls
        ``getTunnelStatus`` for the outcome.  It starts once the
        connection's cancel or sign-out sent before it is done
        (:meth:`cancel_tunnel_login`), which would otherwise cancel
        this sign-in, the one that replaced the cancelled one; a
        cancel sent after it is not held up behind it.  The reply
        repeats the command's ``generation``, the click's number (0
        when it carries none), as the other tunnel commands do: the
        sheet drops the late reply of a sign-in a newer one replaced,
        and opens no tab for it.

        Args:
            cmd: The ``startTunnelLogin`` command (``provider``:
                ``google`` or ``okta``; optional ``server``, the tunnel
                server's address, ``name``, the name to ask for, and
                ``generation``, the click's number).
            ctx: The transport context of the current call.
        """
        self._spawn_behind(self._pending_logins, (cmd["connId"], ""), self._reply_from_thread(
            ctx.endpoint, "startTunnelLogin", {"generation": request_generation(cmd)},
            self._backend._start_tunnel_login,
            str_field(cmd, "provider"), str_field(cmd, "server"), str_field(cmd, "name"),
        ))

    async def run_update(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Run the KISS Sorcar installer to update the checkout.

        Args:
            cmd: The ``runUpdate`` command (unused).
            ctx: The transport context of the current call; supplies
                the requesting ``conn_id`` so acknowledgement
                notifications reach only the requesting window.
        """
        await self._backend._handle_run_update(ctx.conn_state["conn_id"])

    async def update_models(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Refresh the user-local model catalog (``~/.kiss/MODEL_INFO.json``).

        Services the settings panel's "Update Models" button: the daemon
        runs ``kiss.scripts.update_models --model-info`` against the
        user-local catalog copy as a detached subprocess.

        Args:
            cmd: The ``updateModels`` command (unused).
            ctx: The transport context of the current call; supplies
                the requesting ``conn_id`` so acknowledgement
                notifications reach only the requesting window.
        """
        await self._backend._handle_update_models(ctx.conn_state["conn_id"])

    async def snooze_update(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Snooze the update notification for 24 hours.

        Services the "Remind me later" action of the update toast:
        records the snooze in the update-check cache and rebroadcasts
        the ``update_available`` state so every client's toast
        disappears.

        Args:
            cmd: The ``snoozeUpdate`` command; its optional ``latest``
                field names the release being snoozed.
            ctx: The transport context of the current call (unused —
                the resulting rebroadcast must reach every window).
        """
        latest = cmd.get("latest")
        await self._backend._handle_snooze_update(
            latest if isinstance(latest, str) else "",
        )

    async def tips_opt_out(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Persist, or forget, the "Don't show tips again" choice.

        Services the tips window's checkbox.  The choice is the marker
        file ``$KISS_HOME/TIPS_DISABLED`` that ``tips_data`` reads, so
        a choice made in one browser holds in every browser.  ``optOut``
        ``false`` (checkbox unticked again) removes the marker; absent
        or any other value opts out.

        Args:
            cmd: The ``tipsOptOut`` command with an optional boolean
                ``optOut``.
            ctx: The transport context of the current call (unused).
        """
        opt_out = cmd.get("optOut") is not False
        await asyncio.to_thread(_write_tips_opt_out_marker, opt_out)

    async def dismiss_notice(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Service a toast's "Do not show this again" checkbox.

        The notices that offer the box are those of
        :attr:`notice_dismissals` ("VS Code extension removed").  The
        dismissal of each is a marker file under ``$KISS_HOME``, so
        the choice holds in every browser of this daemon.  Every
        window then gets a ``close`` for the toast.  An unknown id is
        ignored.

        The id joins :attr:`dismissed_notices` before the marker is
        written.  A ``ready`` reads the marker on a worker thread and
        sends the notice later, on the event loop, where it skips the
        ids of that set: a notice read before this dismissal is sent
        before the ``close`` below or not at all, never after it (the
        page would put the toast back).

        Args:
            cmd: The ``dismissNotice`` command with the notification ``id``.
            ctx: The transport context of the current call (unused —
                the close must reach every window).
        """
        notice_id = str_field(cmd, "id")
        dismiss = self.notice_dismissals.get(notice_id)
        if dismiss is None:
            return
        self.dismissed_notices.add(notice_id)
        await asyncio.to_thread(dismiss)
        self._backend._printer.broadcast({"type": "notification", "id": notice_id, "close": True})

    def _signin_reply(
        self, conn_id: str, attempt: str = ""
    ) -> Callable[[dict[str, Any], bool], None]:
        """A :data:`kiss.server.signin.Reply` for the window of *conn_id*.

        Args:
            conn_id: The window that clicked.
            attempt: The click's token (the ``attempt`` of its
                ``signinLogin`` / ``signinPaste``), echoed on the
                window's own answers (``signinUrl``, ``signinError``)
                so the page tells them from an earlier click's; the
                broadcast ``signinDone`` is every window's and carries
                none.  Empty: nothing is echoed.
        """
        printer = self._backend._printer

        def reply(event: dict[str, Any], everyone: bool) -> None:
            if attempt and not everyone:
                event = {**event, "attempt": attempt}
            broadcast_to_conn(printer, event, "" if everyone else conn_id)

        return reply

    async def signin_login(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Service a click on a provider button of the sign-in window.

        Starts the brand's ``$KISS_HOME/signin login <provider>``
        (:class:`kiss.server.signin.SigninLogin`); the window gets
        ``signinUrl`` as soon as the hook prints the page to open, every
        window ``signinDone`` when the sign-in succeeds, the clicking
        window ``signinError`` when it fails or another window ends it.

        Args:
            cmd: The ``signinLogin`` command with the ``provider`` id
                and, from a page that tells its clicks apart, the
                click's ``attempt`` token.
            ctx: The transport context of the current call; supplies
                the ``conn_id`` the URL and errors are stamped with.
        """
        conn_id = ctx.conn_state["conn_id"]
        attempt = str_field(cmd, "attempt")
        ctx.conn_state["signin_clicked"] = True  # see signin_paste
        reply = self._signin_reply(conn_id, attempt)
        await asyncio.to_thread(
            self.signin.start, str(cmd["provider"]), reply, conn_id, attempt
        )

    async def signin_paste(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Forward a pasted redirect URL or code to the running sign-in hook.

        For a browser on another machine, whose redirect to the hook's
        loopback port cannot land.  Without a running login of the
        window's own click (:meth:`kiss.server.signin.SigninLogin.paste`)
        the window gets a ``signinError`` saying to start over.  A
        connection that has clicked nothing is a page that reconnected
        since its click (it keeps its paste row), not another window.

        Args:
            cmd: The ``signinPaste`` command with the pasted ``text``
                (and the click's ``attempt`` token, echoed on the error).
            ctx: The transport context of the current call.
        """
        conn_id = ctx.conn_state["conn_id"]
        attempt = str_field(cmd, "attempt")
        owner = conn_id if ctx.conn_state.get("signin_clicked") else ""
        if not await asyncio.to_thread(self.signin.paste, str(cmd["text"]), owner, attempt):
            error = "No sign-in is in progress: click a button to start one."
            self._signin_reply(conn_id, attempt)({"type": "signinError", "error": error}, False)

    async def signin_cancel(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """End the running sign-in hook: the window was closed with "Not now".

        Args:
            cmd: The ``signinCancel`` command (unused).
            ctx: The transport context of the current call; supplies the
                ``conn_id``, so another window's sign-in hears it was ended.
        """
        await asyncio.to_thread(self.signin.cancel, ctx.conn_state["conn_id"])

    async def user_browser_answer(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Take another daemon's answer to a request for the browser of its machine.

        This daemon asked the daemon that shows a task's chat tab to
        open a sign-in page there, or to run a ``use_my_chrome`` action
        in the Chrome there (:class:`~kiss.server.user_browser.UserBrowser`);
        the answer wakes the task thread that waits for it.

        Args:
            cmd: The ``userBrowserOpened`` command (``requestId``,
                ``surface``, ``chromeTab``) or a ``userChromeResult``
                (``requestId``, ``data``, ``more``); one that answers
                no waiting request is dropped.
            ctx: The transport context of the current call.
        """
        self._backend.user_browser.answered(cmd["connId"], cmd)

    async def user_browser_loopback(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Answer a GET that a sign-in's redirect made on another daemon's machine.

        The sign-in page this daemon asked that daemon to open ended
        with the browser redirected to a loopback port, which that
        daemon listens on in this one's stead.  The GET is made against
        this machine's own loopback and its answer returned as a
        ``userBrowserLoopbackReply`` (``requestId``, ``status``,
        ``contentType``, ``body`` in base64) to the requester only;
        :meth:`~kiss.server.user_browser.UserBrowser.serve_loopback`
        says for which ports.  The listener may take seconds, and each
        connection's commands are dispatched one at a time, so the
        reply is produced by a background task.

        Args:
            cmd: The ``userBrowserLoopback`` command (``requestId``,
                ``port``, ``target``).
            ctx: The transport context of the current call.
        """
        self._spawn_reply(self._reply_from_thread(
            ctx.endpoint, "userBrowserLoopback", {"requestId": cmd["requestId"]},
            self._backend.user_browser.serve_loopback,
            cmd["connId"], cmd["port"], cmd["target"],
        ))

    async def update_when_idle(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Arm (or cancel) an update that runs once no task is running.

        Services the "Update when idle" action of the update toast:
        the daemon polls its agent registry and launches ``install.sh``
        the first time no task is in flight.  The ``update_available``
        state is rebroadcast with ``pendingIdle`` so every chat window's
        toast reflects the armed state.

        Args:
            cmd: The ``updateWhenIdle`` command; ``cancel: true`` disarms
                a pending idle update instead of arming one.
            ctx: The transport context of the current call (unused —
                the resulting rebroadcast must reach every window).
        """
        await self._backend._handle_update_when_idle(cancel=cmd.get("cancel") is True)

    async def ping(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Answer a client's ordering probe with a direct ``pong``.

        A connection's commands are dispatched one after another, so
        the ``pong`` reaches the sender only once every command it sent
        before the ``ping`` has been taken, and after what those
        commands said to it
        (:meth:`WebPrinter.queued_sends
        <kiss.server.web_server.WebPrinter.queued_sends>`).  The
        chat page's transport (``media/transport.js``) relies
        on the first: after a (re)connect it flushes the commands queued
        while the socket was down, sends ``ping`` and keeps the batch
        until ``pong`` arrives, re-sending it on the next connection if
        this one dies first.  Another daemon's
        :class:`~kiss.agents.sorcar.machines.MachineLink` pings this
        one the same way, and relies on the second: the refusal of a
        command it sent between two ``ping``s is the ``error`` before
        the second ``pong``.  The ``pong`` names this machine (its short
        host name, ``machine``) so that daemon can label this machine
        by its name rather than by the address it was registered at,
        and the brand installed here (``brand``,
        :func:`~kiss.server.machine_brand.brand_info`), which that
        daemon's pages greet with on the welcome screen of a chat
        whose tasks run here.  The name is the owner's to know: a
        guest's page, which registers no machine, is answered without
        it.  A ``ping`` of the owner's that asks for them is also told
        what this machine is made of (``specs``,
        :func:`~kiss.server.machine_specs.specs`: its ``cores``, and
        its ``ram`` and ``disk`` in bytes), which ``/machine list``
        of that daemon prints.  A guest's page needs the ``pong``
        alone: what the machine is made of is the owner's.

        The ``pong`` says whose command the ``ping`` was taken for
        (``user``).  A daemon that has this machine registered pings
        it for one of its own users to learn whether this machine
        lets that user in (:func:`~kiss.server.sidebar_panels.ping_for`):
        a ``ping`` of somebody it does not is refused as any command
        is, and a machine from before it refused one answers every
        ``ping``, and names nobody.

        Args:
            cmd: The stamped ``ping`` command; ``specs: true`` asks
                for this machine's specs.
            ctx: The transport context of the current call; the reply
                goes to this sender only.
        """
        pong: dict[str, Any] = {
            "type": "pong",
            "machine": local_machine_name() if cmd["isOwner"] else "",
            "brand": machine_brand.brand_info(),
            "user": cmd["user"],
        }
        if cmd.get("specs") is True and cmd["isOwner"]:
            pong["specs"] = await asyncio.to_thread(machine_specs.specs)
        await self._backend._printer.sends_done(ctx.conn_state.get("said", []))
        await self._backend._reply_direct(ctx.endpoint, pong, "ping")

    async def auth(self, cmd: dict[str, Any], ctx: ApiContext) -> None:
        """Discard an ``auth`` frame on an already-authenticated connection.

        The real handshake is :meth:`authenticate`, run before the
        dispatch loop starts; a repeated frame (a client re-sending its
        queued batch after a reconnect) carries nothing to act on.

        Args:
            cmd: The ``auth`` command (unused).
            ctx: The transport context of the current call (unused).
        """

    async def server_reset(
        self, cmd: dict[str, Any], ctx: ApiContext,
    ) -> None:
        """Restart the kiss-web daemon at the user's request.

        Args:
            cmd: The ``serverReset`` command.  ``confirmed: false`` is
                the click of a page that asked nobody, none of its
                tabs running a task: with a task in flight here the
                page is told to ask first and nothing restarts.  Any
                other command restarts whatever runs.
            ctx: The transport context of the current call; supplies
                the requesting ``conn_id`` so acknowledgement
                notifications reach only the requesting window.
        """
        conn_id = ctx.conn_state["conn_id"]
        if cmd.get("confirmed") is False and self._backend._ask_before_reset(conn_id):
            return
        await self._backend._handle_server_reset(conn_id)

    @staticmethod
    def trajectory_jobs() -> tuple[int, str, bytes]:
        """List all trajectory jobs (the ``/api/jobs`` endpoint).

        Mirrors the ``/api/jobs`` endpoint of the standalone
        trajectory visualizer (:mod:`kiss.viz_trajectory.server`,
        imported lazily so this client-importable module stays light).

        Returns:
            ``(200, "application/json", body)`` with the JSON job
            list.
        """
        from kiss.server import web_server as _ws

        body = json.dumps(_ws.list_jobs(_ws.get_jobs_root())).encode("utf-8")
        return (200, "application/json", body)

    @staticmethod
    def job_trajectories(path: str) -> tuple[int, str, bytes]:
        """Serve one job's trajectory list (``/api/jobs/<job>/trajectories``).

        Mirrors the ``/api/jobs/<job_name>/trajectories`` endpoint of
        the standalone trajectory visualizer.

        Args:
            path: Request path of the form
                ``/api/jobs/<job_name>/trajectories``.  The transport
                has already URL-decoded it exactly once; the job
                segment must NOT be unquoted again or names containing
                literal percent-escapes would spuriously 404.

        Returns:
            ``(200, "application/json", body)`` with the trajectory
            list, a 400 reply for an invalid job name, or a 404 reply
            when the job directory does not exist.
        """
        from kiss.server import web_server as _ws
        from kiss.viz_trajectory.server import discover_job_dirs, load_job_trajectories

        job_name = path[len("/api/jobs/") : -len("/trajectories")]
        # Reject the empty segment and path separators/NUL; a harmless
        # ``..`` SUBSTRING (e.g. the legal name ``job_a..b``, which the
        # listing exposes) is fine because authorization below is exact
        # membership in the discovered allow-list, not path arithmetic.
        if (
            not job_name
            or "/" in job_name
            or "\\" in job_name
            or "\x00" in job_name
            or job_name in (".", "..")
        ):
            return (400, "application/json", b'{"error": "Invalid job name"}')
        jobs_root = _ws.get_jobs_root()
        # Authorize against the SAME allow-list the ``/api/jobs`` listing
        # exposes (``discover_job_dirs`` — only ``job_*`` directories under a
        # recognized ``.kiss.artifacts/jobs`` root), then require the
        # resolved directory to stay inside one of those roots: discovery
        # follows directory symlinks, which could point outside every job
        # root and disclose out-of-tree data.
        discovered = discover_job_dirs(jobs_root)
        job_dir = discovered.get(job_name)
        if job_dir is None or not _job_dir_is_contained(job_dir, discovered):
            body = json.dumps(
                {"error": f"Job '{job_name}' not found"}
            ).encode("utf-8")
            return (404, "application/json", body)
        # Load from the ALREADY-validated directory: with ``job_dir``
        # given, ``load_job_trajectories`` reads it as is and does not
        # re-resolve the name (a second discovery walk), which would
        # discard the containment check above.
        body = json.dumps(
            load_job_trajectories(jobs_root, job_name, job_dir=job_dir)
        ).encode("utf-8")
        return (200, "application/json", body)
