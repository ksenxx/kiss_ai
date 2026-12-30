# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Data behind the right sidebar's global subpanels.

The chat page's side panel stacks global subpanels (what is of one
task is in the chat's Task Info line).  This module answers for:

* **Schedule** lists the scheduled cron jobs
  (:mod:`kiss.agents.sorcar.cron_agent`), answered by
  :func:`cron_jobs_report` for the ``getCronJobs`` command;
* the **machines** the bottom strip's drop-down offers: the local
  machine and every registered remote machine
  (:mod:`kiss.agents.sorcar.machines`) with its reachability,
  answered by :func:`machines_report` for the ``getMachines`` command;
  a ``machineAction`` adds or deletes one, see :func:`machine_action`;
* **Apps** lists every third-party channel agent with its
  authentication state, its connected accounts and the task channel
  of each (an always-on gateway on one of the account's chats),
  answered by :func:`apps_reply` for the ``getAppsStatus`` command;
  the accounts window of an app sends ``appAction`` to stop the
  channel of an account or to disconnect the account, see
  :func:`app_action`;
* **Spend** draws a daily cost heatmap and cost-by-model bars from the
  task history, answered by :func:`spend_report` for the
  ``getSpendReport`` command;
* **Recommendations** lists the next tasks the last
  ``/recommendations`` run suggested (fifty, by a 6-hourly default
  cron job, :data:`kiss.agents.sorcar.cron_agent.DEFAULT_JOBS`) that
  the user has not run, answered by
  :func:`recommendations_report` for the ``getRecommendations``
  command; a click on one sends ``recommendationClicked``, recorded by
  :func:`recommendation_clicked` for the next run to learn from, and
  one the card has shown is deleted a turn of the card later
  (``recommendationSeen``, :func:`recommendation_seen`).

The Schedule subpanel's edit / run / pause / delete buttons send
``cronAction``, applied by :func:`kiss.agents.sorcar.cron_agent.apply_job_action`.

Every subpanel shows the machine the bottom strip's drop-down has
picked: a command carrying ``machine`` is answered by that machine's
daemon instead (:data:`MACHINE_FORWARDERS`).

Probing the apps imports every channel module and builds its agent, so
it runs in a short-lived subprocess
(``python -m kiss.agents.third_party_agents.auth_status``) and the
result is cached for :data:`APPS_STATUS_TTL_SECONDS`; concurrent
requests share one probe.  Probing the machines pings each one through
its cached daemon link (concurrently, one thread per machine) and the
result is cached for :data:`MACHINES_STATUS_TTL_SECONDS` (for
:data:`MACHINES_DOWN_TTL_SECONDS` while a machine is unreachable).
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import math
import re
import secrets
import shlex
import socket
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

from kiss.agents.seas.recommendations.feedback import record_click
from kiss.agents.seas.recommendations.recommendations_sea import (
    MAX_RECOMMENDATIONS,
    drop_recommendation,
    load_recommendations,
    open_recommendations,
)
from kiss.agents.sorcar import cron_agent, machines, package_registry
from kiss.agents.sorcar.exec_bridge import _shared_lookup
from kiss.agents.sorcar.persistence import (
    _EVERY_ROW,
    _RowFilter,
    _spend_by_day_and_model,
    task_chat_id,
)
from kiss.agents.sorcar.sea_settings import file_stamp
from kiss.agents.third_party_agents import channel_accounts
from kiss.agents.third_party_agents.auth_status import (
    PROBE_PROCESS_TIMEOUT_SECONDS,
    _channel_module,
    disconnect,
    probe_statuses,
)
from kiss.core import guest, user_context
from kiss.server import users

logger = logging.getLogger(__name__)

APPS_STATUS_TTL_SECONDS = 30.0
MACHINES_STATUS_TTL_SECONDS = 60.0
# How long a report with an unreachable machine is served before the
# machines are pinged again: a laptop back from sleep has its machines
# within seconds of the network returning, and the link's back-off
# keeps a machine that is really down cheap to ask again.
MACHINES_DOWN_TTL_SECONDS = 10.0
# Longest a machine row waits for its host name to resolve (:func:`_resolve_ip`).
DNS_TIMEOUT_SECONDS = 2.0
# Seconds ``codex login --device-auth`` may take to print its code
# (:func:`kiss.core.models.codex_model.codex_device_login`'s default
# *timeout*): a forwarded ``startCodexLogin`` is waited for that long.
_CODEX_LOGIN_TIMEOUT_SECONDS = 60.0
# Seconds a tunnel server's client may take to print its sign-in code:
# a minute for the server's answer, after a download of the client in
# two requests of half a minute each.  A forwarded ``startTunnelLogin``
# is waited for that long.
_TUNNEL_LOGIN_TIMEOUT_SECONDS = 120.0
# Seconds ``codex login status`` may take
# (:func:`kiss.core.models.codex_model.codex_auth_status`'s default
# *timeout*; ``claude auth status`` gets 20, and so does the ``claude``
# that reports the plan's usage, plus the seconds it takes to exit): a
# forwarded ``getCodexStatus`` / ``getClaudeCodeStatus`` /
# ``getClaudeCodeUsage`` is waited for that long.
_CLI_STATUS_TIMEOUT_SECONDS = 30.0
# Seconds a machine may take, beyond a request's usual budget, before
# its ``configData`` reply to a ``saveConfig``.  A save that names a
# SEA as the default model first asks that SEA whether it is a model
# (``_cmd_save_config``) and waits that long for it
# (``sea_commands.MODEL_CHECK_TIMEOUT_SECONDS``); no other save waits
# for a SEA, and none for a listing of the models, which comes after
# the reply.  A machine whose daemon is older lists its models before
# it answers: these seconds cover one slow SEA there.  A forwarded
# ``saveConfig`` is waited for that long.
_SAVE_CONFIG_REPLY_SECONDS = 15.0
# Seconds a machine may take, beyond a request's usual budget, before
# its ``models`` reply to a ``getModels``.  A listing asks every SEA
# whether it is a model: the first one of a daemon imports each script
# for it (a second or two in all, many more on a busy machine), and a
# SEA that is slow to say is waited for
# (``sea_commands.MODEL_CHECK_TIMEOUT_SECONDS``).  A forwarded
# ``getModels`` is waited for that long, on a link lane of its own.
_MODELS_REPLY_SECONDS = 15.0
# Seconds a machine may take, beyond a request's usual budget, before
# its ``machines`` reply: it pings the machines it registered (every
# host name is looked up) and an ``add`` first enrols the new machine.
_MACHINES_REPLY_SECONDS = (
    machines.SSH_TIMEOUT + machines.ENROLL_TIMEOUT + DNS_TIMEOUT_SECONDS
)
# Seconds a machine may take, beyond a request's usual budget, to ask
# the skills registry (``skillSearch``) or the catalogues of extensions
# and plugins (``packageSearch``: its downloads, which all end within
# ``package_registry.SEARCH_SECONDS``, and 15 seconds, which with the
# usual budget are 23 for the rest of the search and the reply's way
# back), and to download a repository, have a model read it and
# install the skill (``skillInstall``) or the package
# (``packageInstall``).
_SKILL_REPLY_SECONDS = {
    "skillSearch": 30.0, "skillInstall": 900.0,
    "packageSearch": package_registry.SEARCH_SECONDS + 15.0, "packageInstall": 900.0,
}

# Held while the apps are probed and while a reply's apps are read, and
# by a popup's action from its start to the reading of its reply
# (reentrant: the action reads the apps itself): no probe overlaps a
# disconnect, and every reply tells of the time before an action or of
# the time after it.
_apps_lock = threading.RLock()
# What a page orders the ``appsStatus`` replies by (:func:`apps_reply`):
# this process, and the count of its replies in the order they were read.
_APPS_RUN = secrets.token_hex(8)
_apps_serials = itertools.count(1)
_apps_cache: list[dict[str, Any]] = []
# When the last probe (which may have failed) finished: a failed
# probe also counts as fresh for the TTL, so callers queued behind it
# share its outcome instead of each starting another probe, one that
# took longer than the TTL too.  A ``time.monotonic()`` reading, as
# every time a cache here is aged by: a wall clock that steps back (an
# NTP correction) would keep the cache fresh for the length of the
# step, Refresh included.
_apps_attempted_at = -math.inf
# When that probe started: a refresh asked for before then is answered by it.
_apps_started_at = -math.inf
# The lock and the two values above are the owner's.  A guest's Connectors
# panel shows the guest's own sign-ins (the probe reads the store of whoever
# asks), so each guest has their own, by store: a lock, and when their last
# probe started and finished and what it found.  Nobody waits for another
# user's probe.  One entry per guest store of this machine (``users/<slug>``),
# so as many as it has users; none is dropped: a dropped lock would let two
# probes of one store run at once.
_guest_apps: dict[str, tuple[float, float, list[dict[str, Any]]]] = {}
_guest_apps_locks: dict[str, threading.RLock] = {}
_NO_GUEST_CHANNEL = "A task channel is the owner's on this machine: a guest has none to stop."
# Longest an app action waits for the cron store's lock (:func:`_apply_app_action`):
# it holds the apps lock meanwhile, and with it every Connectors reply.
STORE_LOCK_TIMEOUT_SECONDS = 10.0
STORE_BUSY = "The schedule is being changed elsewhere and stayed busy; try again."


def _epoch_ms(timestamp: Any) -> int:
    """Return *timestamp* (epoch seconds) in epoch milliseconds, 0 when unset or unreadable.

    Times travel as epoch numbers, never zone-less local strings: the
    browser showing them may sit in another time zone than the daemon.
    A stored time that is no finite number is none: the scheduler keeps
    a job it disabled as malformed in the store with the time it could
    not read, and the panel still lists that job and the others.
    """
    try:
        return int(float(timestamp or 0) * 1000)
    except (TypeError, ValueError, OverflowError):  # text, a list, NaN, Infinity
        return 0


def cron_jobs_report(visible: _RowFilter = _EVERY_ROW) -> list[dict[str, Any]]:
    """Return the scheduled cron jobs in display order.

    Enabled jobs come first, each group sorted by next run time (jobs
    with no next run last).

    Args:
        visible: The tasks the asker may see (``access.visible_tasks_sql``):
            a row links to its last run only when that task is one of them.

    Returns:
        One dict per job: ``id``, ``name``, ``schedule``, ``kind``
        (``"prompt"`` or ``"command"``), ``what`` (the prompt or command
        text), ``enabled``, ``running``, ``nextRunAt`` / ``lastRunAt``
        (epoch milliseconds, 0 when none), ``lastStatus`` (``"ok"`` or
        ``"silent"`` for a run that succeeded, ``"error"`` for one that
        failed, ``"missed"`` for a guest's run that a locked store kept
        from starting, ``""`` before the first), ``lastEndedAt`` (when that
        outcome was recorded, epoch milliseconds, 0 when there is none;
        for an outcome recorded before the store kept that time, the
        start of the last scheduled run), ``workDir`` and, for the row's link to its
        last run, ``lastTaskId`` and ``lastChatId``: the daemon task
        of that run and the chat it is in, both ``""`` when the run
        had no task (a command job) or the task is no longer in the
        history, or is none *visible* keeps.
    """
    running = cron_agent.running_job_ids()
    rows = []
    for job in cron_agent.load_jobs():
        job_id = str(job.get("id") or "")
        is_command = bool(job.get("command"))
        last_status = str(job.get("last_status") or "")
        last_ended_at = job.get("last_finished_at") or job.get("last_run_at")
        last_task_id = str(job.get("last_task_id") or "")
        last_chat_id = task_chat_id(last_task_id, visible) if last_task_id else ""
        rows.append({
            "id": job_id,
            "name": str(job.get("name") or job_id),
            "schedule": str(job.get("schedule") or ""),
            "kind": "command" if is_command else "prompt",
            "what": str(job.get("command") or job.get("prompt") or ""),
            "enabled": bool(job.get("enabled", True)),
            "running": job_id in running,
            "nextRunAt": _epoch_ms(job.get("next_run_at")),
            "lastRunAt": _epoch_ms(job.get("last_run_at")),
            "lastStatus": last_status,
            "lastEndedAt": _epoch_ms(last_ended_at) if last_status else 0,
            "lastTaskId": last_task_id if last_chat_id else "",
            "lastChatId": last_chat_id,
            "workDir": str(job.get("work_dir") or ""),
        })
    rows.sort(key=_cron_row_order)
    return rows


def _cron_row_order(row: dict[str, Any]) -> tuple[bool, float, str]:
    """Sort key of :func:`cron_jobs_report`: enabled first, soonest next run first, then by name."""
    return (not row["enabled"], row["nextRunAt"] or float("inf"), row["name"])


def _add_spend(bucket: dict[str, Any], row: dict[str, Any]) -> None:
    """Add *row*'s ``cost``, ``tokens`` and ``tasks`` into *bucket*."""
    bucket["cost"] += row["cost"]
    bucket["tokens"] += row["tokens"]
    bucket["tasks"] += row["tasks"]


def _spend_bucket(**tags: str) -> dict[str, Any]:
    """Return a zeroed ``{cost, tokens, tasks}`` sum carrying *tags* (``date``, ``model``)."""
    return {**tags, "cost": 0.0, "tokens": 0, "tasks": 0}


def spend_report(own: _RowFilter = _EVERY_ROW) -> dict[str, Any]:
    """Return the task history's spend, by day, by model and by day and model.

    Sums the persisted ``cost`` and ``tokens`` columns over the same
    row set the History sidebar lists (sub-agent rows excluded: their
    usage is already folded into their parent's totals), so the Spend
    subpanel's all-time line, daily heatmap and cost-by-model bars
    agree with each other and with the history.

    Args:
        own: Only the spend of the tasks this filter keeps: those the
            asker started (``access.own_rows_sql``), whoever they are
            shared with.  Every task by default.

    Returns:
        ``total``: all-time ``{cost, tokens, tasks}``;
        ``days``: ``{date, cost, tokens, tasks}`` per local calendar
        day with at least one task, in ascending date order;
        ``totalByModel``: ``{model, cost, tokens, tasks}`` per model, in
        descending cost order;
        ``daysByModel``: ``{"YYYY-MM-DD": [{model, cost, tokens,
        tasks}, ...]}``, each day's models in descending cost order.
    """
    total = _spend_bucket()
    days: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    days_by_model: dict[str, list[dict[str, Any]]] = {}
    for row in _spend_by_day_and_model(own):
        date, model = str(row["date"]), str(row["model"])
        _add_spend(total, row)
        _add_spend(days.setdefault(date, _spend_bucket(date=date)), row)
        _add_spend(by_model.setdefault(model, _spend_bucket(model=model)), row)
        day_models = days_by_model.setdefault(date, [])
        day_models.append({key: row[key] for key in ("model", "cost", "tokens", "tasks")})
    return {
        "total": total,
        "days": list(days.values()),
        "totalByModel": sorted(by_model.values(), key=lambda m: -m["cost"]),
        "daysByModel": days_by_model,
    }


_GATEWAY_WORD = re.compile(cron_agent._SHELL_WORD)
"""A word of the simple command that runs a gateway."""

_GATEWAY_REDIRECTION = re.compile(
    rf"{cron_agent._REDIRECTION}|\d*[<>]&(?:\d+|-){cron_agent._WORD_END}"
)
"""A redirection among those words, as ``sh`` and bash both read it.

An operator with the word it takes (``2>/dev/null``, ``>> "$HOME/gw.log"``:
:data:`kiss.agents.sorcar.cron_agent._REDIRECTION`) or the copy or the
closing of a descriptor (``2>&1``, ``<&-``).
"""

_GATEWAY_END = re.compile(r"[ \t]*(?:#|[;|\n]|&(?!>)|\Z)")
"""Where that simple command ends: a comment, a control operator, a newline or the text's end.

``&>`` is none of them: it is a redirection for bash, and for ``sh``
the end of the command and the start of another one.
"""

_LITERAL_WORD = re.compile(r"""(?:[^'"\\$*?\[{]|\\.|'[^']*'|"(?:[^"\\$]|\\.)*")+""")
"""A word (:data:`kiss.agents.sorcar.cron_agent._SHELL_WORD`) that the shell passes on as written.

Its quotes and backslashes aside: it holds no variable, and outside
quotes no ``*``, ``?``, ``[`` or ``{``, which the shell may replace
with other words (file names, the alternatives between braces).  A
leading ``~`` passes for written: the shell puts one word in its
place, a home directory, which is no option, and no account name that
:func:`kiss.agents.third_party_agents.channel_accounts.checked`
allows begins with it.
"""


def _gateway_words(command: str) -> list[str] | None:
    """Return the words of the simple command that *command* begins with, as written.

    The program first, which may be looked up
    (:data:`kiss.agents.sorcar.cron_agent._LOOKUP`), then every word
    the shell passes it, up to the command's end (:data:`_GATEWAY_END`).
    The redirections are left out: one may stand anywhere among the
    words, before the program too, and the words after it are the
    program's all the same.

    Args:
        command: The shell command of a job (empty for a prompt job).

    Returns:
        The words in their order, quotes and all (none for a command
        without any), or ``None`` when the command cannot be read, as
        the program may get other words than the ones written:
        something before its end is neither a word that the shell and
        this reader split alike
        (:data:`kiss.agents.sorcar.cron_agent._SHELL_WORD`) nor a
        redirection (a substitution, bash's ``&>``).
    """
    words: list[str] = []
    rest = command.lstrip(" \t\n")
    while not _GATEWAY_END.match(rest):
        step = _GATEWAY_REDIRECTION.match(rest)
        if step is None:
            # Only the program is looked up.
            lookup = None if words else cron_agent._LOOKUP.match(rest)
            step = lookup or _GATEWAY_WORD.match(rest)
            if step is None:
                return None
            words.append(step.group())
        rest = rest[step.end():].lstrip(" \t")
    return words


# The options of a channel CLI that make it run no gateway tick but
# exit after an account's or a pairing's chore (``channel_main``).
_ADMIN_OPTIONS = ("--approve", "--list-pending", "--list-workspaces", "--delete-workspace")


def _gateway_options(arguments: list[str]) -> dict[str, str] | None:
    """Return the long options that a gateway's launcher given *arguments* reads.

    Each option with its value (``--workspace=work`` or ``--workspace
    work``), the last one of a repeated option, as the channel CLI's
    parser (no abbreviations) takes it.  A flag is mapped to the word
    after it, which is never read.

    Args:
        arguments: The words after the program in the command of a
            gateway job, as written (see :func:`_gateway_words`).

    Returns:
        ``{"--workspace": "work", "--channel": "#eng"}``, a value
        being ``""`` when no word follows its option; ``None`` when the
        words cannot be read: one of them is one the shell may replace
        with others (:data:`_LITERAL_WORD`).
    """
    if not all(_LITERAL_WORD.fullmatch(word) for word in arguments):
        return None
    options: dict[str, str] = {}
    # Each word with the one after it; nothing follows the last word.
    for word, after in itertools.pairwise([*shlex.split(" ".join(arguments)), ""]):
        name, equals, value = word.partition("=")
        if name.startswith("--"):
            options[name] = value if equals else after
    return options


def _gateway_of(job: dict[str, Any]) -> tuple[str, str | None, str] | None:
    """Return the app, the account and the chat of the gateway that the stored *job* ticks.

    An app's task channel is an always-on gateway: a cron command job
    that ticks the app's channel CLI on one chat of one account
    (:func:`kiss.agents.sorcar.cron_agent.gateway_command`), running a
    task per message sent there and answering in the chat.  The app,
    the chat and the account are read off the same words, the ones the
    shell passes the launcher (:func:`_gateway_words`): the gateway
    reader of the cron agent
    (:func:`kiss.agents.sorcar.cron_agent.gateway_target`) stops at a
    redirection, so it is given the command without them.  A job is
    the channel of the account its command names (``--workspace``,
    :func:`_gateway_options`, ``default`` without one) and of no other:
    one whose command or account cannot be read, or whose account is
    none of the app, is nobody's to show or to stop here (the Schedule
    subpanel lists it).  Its chat is that of its last ``--channel``, the
    one the CLI polls.  A command with an admin option
    (:data:`_ADMIN_OPTIONS`) ticks no gateway: the CLI does that chore
    and exits.

    Returns:
        ``(app, account, chat)``, the account ``None`` when it cannot
        be read; ``None`` for a job that ticks no gateway.
    """
    words = _gateway_words(str(job.get("command") or "")) or []
    target = cron_agent.gateway_target(" ".join(words))
    if not target:
        return None
    options = _gateway_options(words[1:])
    if options is None:
        return target[0], None, target[1]
    if any(option in options for option in _ADMIN_OPTIONS):
        return None
    account = options.get("--workspace", channel_accounts.DEFAULT)
    return target[0], account, options.get("--channel", target[1])


def _channel_jobs() -> dict[str, list[dict[str, Any]]]:
    """Return the stored gateway jobs of each app, each with its ``chat`` and its ``account``.

    Returns:
        ``{"slack": [job, ...]}``: the jobs of the cron store by the
        app whose gateway they tick (:func:`_gateway_of`).
    """
    found: dict[str, list[dict[str, Any]]] = {}
    for job in cron_agent.load_jobs():
        gateway = _gateway_of(job)
        if gateway:
            app, account, chat = gateway
            found.setdefault(app, []).append({**job, "chat": chat, "account": account})
    return found


def _channel_view(jobs: list[dict[str, Any]], account: str) -> dict[str, Any] | None:
    """Return the task channel of *account* of an app as the Connectors subpanel shows it.

    Args:
        jobs: The app's gateway jobs (see :func:`_channel_jobs`).
        account: The account of the app.

    Returns:
        ``{"chats": [...], "error": "..."}`` for the account's jobs that
        are scheduled (not paused): the chats they serve and, when the
        last tick of one failed, what it said ("" otherwise); ``None``
        when no job of the account is scheduled.
    """
    live = [job for job in jobs if job["account"] == account and job.get("enabled", True)]
    if not live:
        return None
    errors = [
        str(job.get("last_summary") or "the last check failed")[:300]
        for job in live
        if job.get("last_status") == "error"
    ]
    return {"chats": [job["chat"] for job in live], "error": errors[0] if errors else ""}


@functools.cache
def one_account(name: str) -> str:
    """Return why app *name* holds one account on this machine.

    The sentence is the app's agent class's
    (:attr:`~kiss.agents.third_party_agents._channel_agent_utils.BaseChannelAgent.one_account`),
    which is imported for it and not built.

    Args:
        name: The app's name, e.g. ``"whatsapp"``.

    Returns:
        The sentence for the user; ``""`` for an app that can hold
        several accounts, and for one whose agent cannot be loaded (the
        probe reports what is wrong with it).
    """
    try:
        return _channel_module(name)[1].one_account
    except Exception:  # noqa: BLE001 - whatever stops the import; the probe names it
        return ""


def _app_view(app: dict[str, Any], jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a probed app as the Connectors subpanel shows it.

    Args:
        app: The app's status of the probe (see
            :func:`kiss.agents.third_party_agents.auth_status.channel_status`).
        jobs: The app's gateway jobs (see :func:`_channel_jobs`).

    Returns:
        *app* with its ``accounts`` as ``{"name": ..., "channel": ...}``
        each, the channel being the account's own (see
        :func:`_channel_view`); ``oneAccount`` (see :func:`one_account`);
        and ``channel``, the channel of the account ``default``, signed
        in or not.  A page from before an app had accounts reads it,
        and the buttons of that page name no account, so they act on
        ``default`` (:func:`action_account`): it offers to stop what
        its "Stop channel" stops, and to disconnect once that is
        stopped.
    """
    accounts = [{"name": name, "channel": _channel_view(jobs, name)} for name in app["accounts"]]
    return {
        **app, "accounts": accounts, "oneAccount": one_account(app["name"]),
        "channel": _channel_view(jobs, channel_accounts.DEFAULT),
    }


def apps_reply(refresh: bool = False, can_end: bool = False) -> dict[str, Any]:
    """Return the ``appsStatus`` reply: the apps, and how new this reading of them is.

    Serves the cached probe result while the last probe (successful or
    not) is younger than :data:`APPS_STATUS_TTL_SECONDS`; otherwise (or
    with *refresh*) runs a new probe.  Callers that ask while a probe
    runs wait for it and share its outcome, a refresh too: its request
    is timed before the wait, and a probe that started after it
    answers it (one that started before may have read the sign-ins
    before the change the refresh is for).  Blocks for the probe's duration, so async callers run
    it in a thread.  The task channels are read from the cron store on
    every call: one set up or stopped shows on the next reply.

    Replies may reach a page in another order than their apps were read
    in: a poll and a popup's action are answered by two background
    tasks, and travel on two lanes to a remote machine.  A poll read
    before an action and shown after it would put back the channel the
    action stopped.  So ``run`` names this process and ``serial`` counts
    its replies in the order their apps were read (the probe's result,
    the channels and the number are taken under one hold of the lock),
    and a page paints no reply of the run it shows with a lower serial
    than the one shown.

    Args:
        refresh: Probe again even when the cache is fresh.
        can_end: Whether a guest who locks their files while this
            call probes or waits for a probe ends it
            (:func:`kiss.core.guest.store_held`): for a reply nobody
            but the page asked for, which can be asked for again.

    Returns:
        ``{"type": "appsStatus", "apps": [...], "run": "...", "serial": n}``:
        ``apps`` are the status dicts (see
        :func:`kiss.agents.third_party_agents.auth_status.channel_status`)
        of the last successful probe (none before the first one), each
        with its accounts and their channels (see :func:`_app_view`).
        For a guest (:mod:`kiss.core.user_context`) the apps are the
        guest's own sign-ins, probed and cached apart from everybody
        else's, and no account has a channel: the gateways are the
        owner's.

    Raises:
        kiss.core.guest.Refused: The files of the guest who asks are
            closed (:func:`kiss.core.guest.store_held`): the sign-ins
            are in them, and nothing is probed or served.  With
            *can_end* also when the guest locked them meanwhile: the
            probe is ended, and nothing of it is kept.
    """
    global _apps_cache, _apps_attempted_at, _apps_started_at
    requested_at = time.monotonic()
    ctx = user_context.current()
    with guest.store_held(can_end) as ended, _apps_lock_of(ctx):
        if ctx is None:
            started_at, attempted_at, cached = _apps_started_at, _apps_attempted_at, _apps_cache
        else:
            started_at, attempted_at, cached = _guest_apps.get(
                str(ctx.store), (-math.inf, -math.inf, []),
            )
        # Aged from when the last probe ended; a probe that started
        # while this caller waited for the lock already answers a refresh.
        if (
            time.monotonic() - attempted_at >= APPS_STATUS_TTL_SECONDS
            or (refresh and started_at < requested_at)
        ):
            ended()  # Who waited behind a probe that was told to end starts none.
            started_at = time.monotonic()
            apps = probe_statuses(ended)
            attempted_at = time.monotonic()
            if apps:
                cached = apps
            if ctx is None:
                _apps_started_at, _apps_attempted_at, _apps_cache = started_at, attempted_at, cached
            else:
                _guest_apps[str(ctx.store)] = (started_at, attempted_at, cached)
        channels = _channel_jobs() if ctx is None else {}
        return {
            "type": "appsStatus",
            "apps": [_app_view(app, channels.get(app["name"], [])) for app in cached],
            "run": _APPS_RUN, "serial": next(_apps_serials),
        }


def apps_reply_to(cmd: dict[str, Any]) -> dict[str, Any]:
    """Return the reply to the ``getAppsStatus`` command *cmd*.

    The reply is built by a background task, after the hold of the
    command on its sender's files was given back: a guest may have
    locked them by then, or may lock them while the apps are probed,
    which ends the probe.

    Args:
        cmd: The command (optional ``refresh``).

    Returns:
        :func:`apps_reply`; for a guest whose files are closed, what
        the command is told at the door (:func:`refused_panel_reply`).
    """
    try:
        return apps_reply(bool(cmd.get("refresh")), can_end=True)
    except guest.Refused as refused:
        return refused_panel_reply(cmd, str(refused))


def _apps_lock_of(ctx: user_context.UserContext | None) -> threading.RLock:
    """Return the lock of the Connectors state of *ctx*'s user (``None``: the owner)."""
    if ctx is None:
        return _apps_lock
    return _guest_apps_locks.setdefault(str(ctx.store), threading.RLock())


def apps_status(refresh: bool = False) -> list[dict[str, Any]]:
    """Return every channel agent's authentication status and task channel.

    Args:
        refresh: Probe again even when the cache is fresh.

    Returns:
        The ``apps`` of :func:`apps_reply`.
    """
    apps: list[dict[str, Any]] = apps_reply(refresh)["apps"]
    return apps


def action_account(cmd: dict[str, Any]) -> str:
    """Return the account that the ``appAction`` command *cmd* is on.

    Args:
        cmd: The command.

    Returns:
        Its ``account``; ``default`` for a command without the field,
        as a page from before an app had accounts sends it; ``""`` for
        one that is no string, which names no account: no action takes
        it (:func:`_action_refusal`).
    """
    account = cmd.get("account", channel_accounts.DEFAULT)
    return account if isinstance(account, str) else ""


def _action_refusal(action: str, name: str, account: str) -> str:
    """Return why the button *action* of *account* of app *name* is not applied.

    Asked before anything is touched: an account's gateway jobs are
    found by its name, and its sign-in is forgotten by it.

    Args:
        action: The button.
        name: The app's name.
        account: The account of the app.

    Returns:
        ``""`` for ``stopChannel`` or ``disconnect`` on an account name
        (:func:`kiss.agents.third_party_agents.channel_accounts.checked`)
        or on an account the app's probe lists under another name (a
        Slack workspace from before the names had a rule); else the
        error text for the user.
    """
    if action not in ("stopChannel", "disconnect"):
        return f"unknown action {action!r}"
    try:
        channel_accounts.checked(account)
    except ValueError as exc:
        listed = [
            kept["name"] for app in apps_status() if app["name"] == name
            for kept in app["accounts"]
        ]
        return "" if account in listed else str(exc)
    return ""


def _apply_app_action(action: str, name: str, account: str) -> str:
    """Stop the task channel of an account and, for ``disconnect``, forget its sign-in.

    The task channels are the owner's gateway jobs: a guest's
    ``disconnect`` forgets the guest's own sign-in and removes no job,
    and a guest has no channel to stop.

    The jobs are read, picked and saved in one hold of the store lock,
    each for the gateway its command names then (:func:`_gateway_of`)
    and not for its id: an edit that turned a job into another
    account's gateway meanwhile keeps it, and so does a job that only
    shares the id.  A store that cannot be read is an error, and
    nothing is disconnected: its gateways may still be there.

    Args:
        action: ``stopChannel`` or ``disconnect``.
        name: The app's name.
        account: The account of the app (see :func:`_action_refusal`).

    Returns:
        ``""`` on success, else the error text for the user.
    """
    if user_context.current() is not None:
        return disconnect(name, account) if action == "disconnect" else _NO_GUEST_CHANNEL
    try:
        with cron_agent._jobs_lock(blocking=True, timeout=STORE_LOCK_TIMEOUT_SECONDS):
            try:
                jobs = cron_agent.load_jobs(strict=True)
            except ValueError as exc:
                return str(exc)
            kept = [job for job in jobs if (_gateway_of(job) or ())[:2] != (name, account)]
            if len(kept) < len(jobs):
                cron_agent.save_jobs(kept)
    except TimeoutError:
        return STORE_BUSY
    return disconnect(name, account) if action == "disconnect" else ""


def app_action(
    action: str, name: str, account: str = channel_accounts.DEFAULT,
) -> dict[str, Any]:
    """Apply a button of an account in an app's accounts window of the Connectors subpanel.

    A button that is none, or one of an account that is none, is
    refused before anything is touched (:func:`_action_refusal`), and
    the apps are then read as they are.
    ``stopChannel`` removes the gateway jobs of that account of the app
    (its task channel, see :func:`_channel_jobs`), paused ones too: its
    chat is polled no more.  ``disconnect`` does the same, then forgets
    the account's sign-in on this machine
    (:func:`kiss.agents.third_party_agents.auth_status.disconnect`) and
    probes again; when the probe still finds the account connected (its
    sign-in came back, or the probe did not run and the last answer is
    shown), the error says so.  A probe under way is waited for first:
    it may have read the sign-in that the disconnect removes, and would
    pass for the probe after it.  The lock is held from before the
    action to the end of its reading: no other reply is read in
    between, and the reading asks for its probe after the disconnect.

    The page shows the action as under way until its reply, so one is
    returned also when the action raised (the cron store cannot be
    written, say).

    Args:
        action: ``stopChannel`` or ``disconnect``.
        name: The app's name, e.g. ``"slack"``.
        account: The account of the app, as the reply's ``accounts``
            name it (see :func:`action_account` for a command's).

    Returns:
        The ``appsStatus`` reply (see :func:`apps_reply`) with the
        ``action``, the ``app`` and the ``account`` it named, and
        ``error`` ("" when the action went through).  After an action
        that raised: the ``type``, the ``action``, the ``app``, the
        ``account`` and what was raised as the ``error``, without
        ``apps``, ``run`` and ``serial``, as nothing was read.  For a
        guest whose files are closed nothing is done: the reply is
        what the command is told at the door
        (:func:`refused_panel_reply`).
    """
    echo = {"action": action, "app": name, "account": account}
    try:
        with guest.store_held(), _apps_lock_of(user_context.current()):
            refusal = _action_refusal(action, name, account)
            error = refusal or _apply_app_action(action, name, account)
            reply = apps_reply(refresh=action == "disconnect" and not refusal)
    except guest.Refused as refused:
        return {"type": "appsStatus", "apps": [], **echo, "error": str(refused)}
    except Exception as exc:  # noqa: BLE001 - the page awaits the action's outcome
        logger.warning("app action %s on %s (%s) failed", action, name, account, exc_info=True)
        return {"type": "appsStatus", **echo, "error": f"{type(exc).__name__}: {exc}"}
    if action == "disconnect" and not error:
        for app in reply["apps"]:
            if app["name"] == name and any(kept["name"] == account for kept in app["accounts"]):
                error = (
                    f'The account "{account}" of {app["label"]} still shows as connected'
                    " after the disconnect."
                )
    return {**reply, **echo, "error": error}


_machines_lock = threading.Lock()
# The last ping of every registered machine: (machine, its row without
# the label, which is put on when the report is served, since a history
# fetch may have taught the daemon the host name meanwhile).
_machines_cache: list[tuple[machines.Machine, dict[str, Any]]] = []
# When that ping finished, on the monotonic clock the cache is aged by
# (see ``_apps_attempted_at``), and when it began.
_machines_pinged_at = -math.inf
_machines_ping_started_at = -math.inf


def _resolve_ip(host: str) -> str:
    """Return the IPv4 address *host* resolves to, or *host* itself when it does not.

    ``gethostbyname`` has no timeout of its own: a resolver that drops
    packets holds it for libc's retry schedule (tens of seconds), and
    :func:`_machine_row` runs under ``_machines_lock``, so every
    ``machines`` reply would wait on that one name.  The lookup runs on
    the exec bridge's helper thread for the name
    (:func:`~kiss.agents.sorcar.exec_bridge._shared_lookup`), waited for
    at most :data:`DNS_TIMEOUT_SECONDS`; one that overruns is left to
    end on its own and the host name shown instead, and every later
    lookup of the name joins it until it does, so a resolver that hangs
    holds one thread per name, not one per round of pings.
    """
    try:
        found = _shared_lookup(host, 0).result(DNS_TIMEOUT_SECONDS)
    except (OSError, RuntimeError):  # no such host, no answer in time; out of threads
        return host
    return next((info[4][0] for info in found if info[0] == socket.AF_INET), host)


class NotLetIn(machines.MachineError):
    """A registered machine answered that it does not let in the user it was asked for."""


def ping_for(machine: machines.Machine, user: str, owner: bool) -> dict[str, Any]:
    """Ping the registered *machine* for *user*, a user of this daemon, and return its ``pong``.

    A machine carries out the commands of its owner and of the people
    it lets sign in.  The ``ping`` names whose it is, as every command
    this daemon forwards does: the machine answers one of somebody it
    lets in with a ``pong`` that names that user, and refuses any
    other.

    Args:
        machine: The machine, as registered.
        user: The user's address; ``""`` for the owner of a daemon
            that is signed in nowhere.
        owner: Whether *user* is this daemon's owner.

    Raises:
        NotLetIn: When the machine refuses *user*, with its reason.
        MachineError: When the machine is unreachable.
    """
    pong = machines.link_for(machine).request(
        {"type": "ping", "user": user, "isOwner": owner}, "pong", errors=True,
    )
    if "error" in pong:
        raise NotLetIn(str(pong["error"]))
    return pong


def _machine_row(machine: machines.Machine) -> tuple[machines.Machine, dict[str, Any]]:
    """Ping one registered machine through its cached link and describe it.

    The ``pong`` names the machine's own host name
    (:func:`~kiss.agents.sorcar.machines.note_host`) and the brand
    installed on it (:func:`~kiss.server.machine_brand.brand_info`).
    The machine is pinged for this daemon's owner (:func:`ping_for`),
    whose list this is: a user sees the machines that let them sign
    in, so one that answers that it does not let the owner in has the
    status ``refused``, which no list shows
    (:func:`machines_listing`).  It takes no task and no command from
    here either.

    Returns:
        The machine and its row: ``name`` (as registered), ``address``
        (as registered), ``ip`` (the host's address), ``port`` (the
        port of the URL it is dialled at, 0 for an entry that has no
        URL yet), ``fingerprint`` (of the machine's key,
        :meth:`~kiss.agents.sorcar.machines.Machine.fingerprint`),
        ``local`` (False), ``status`` (``"reachable"``,
        ``"unreachable"`` or ``"refused"``), ``error`` (the reason
        when not reachable) and, when the machine answered and its
        daemon names one,
        ``brand`` (the welcome screen of a chat whose tasks run there
        greets with it).  :func:`machines_report` adds ``label``.
    """
    brand: dict[str, Any] = {}
    try:
        pong = ping_for(machine, users.owner_now(), True)
        status, error = "reachable", ""
        machines.note_host(machine, pong.get("machine"))
        if isinstance(pong.get("brand"), dict):
            brand = {"brand": pong["brand"]}
    except NotLetIn as exc:
        status, error = "refused", str(exc)
    except machines.MachineError as exc:
        status, error = "unreachable", str(exc)
    ip = _resolve_ip(machines.machine_host(machine))
    return machine, {**_registered_row(machine, ip, status, error), **brand}


def _registered_row(
    machine: machines.Machine, ip: str, status: str, error: str,
) -> dict[str, Any]:
    """Return the row of the registered *machine*, but for its label and its brand.

    Args:
        machine: The machine, as registered.
        ip: The address of its host (the host's name where it is not looked up).
        status: ``"reachable"``, ``"unreachable"`` or, before it was
            pinged, ``"checking"``.
        error: Why it is unreachable.
    """
    # 443: an ``https://`` URL that names no port, a tunnel's.
    port = (urlsplit(machine.url).port or 443) if machine.url else 0
    return {
        "name": machine.name, "address": machine.address(), "ip": ip,
        "port": port, "fingerprint": machine.fingerprint(), "local": False,
        "status": status, "error": error,
    }


def _local_row(local_ip: str, local_port: int) -> dict[str, Any]:
    """Return the row of this machine, whose daemon is reached at *local_ip*:*local_port*."""
    name = machines.local_machine_name()
    return {
        "name": name, "label": name, "address": f"https://{local_ip}:{local_port}",
        "ip": local_ip, "port": local_port, "fingerprint": machines.own_fingerprint(),
        "local": True, "status": "reachable", "error": "",
    }


def machines_listing(local_ip: str, local_port: int) -> list[dict[str, Any]]:
    """Return the local machine and every registered machine without pinging any.

    What :func:`machines_report` returns, at once: the registry as it
    is now, for a page to list a machine the moment it is registered
    and to drop one the moment it is removed, while the pings of a
    report (the dial of a machine that does not answer lasts its whole
    budget) are still under way.  Takes no lock: a report holds
    ``_machines_lock`` for as long as it pings.

    Args:
        local_ip: The address the local daemon is reached at.
        local_port: The local daemon's port.

    Returns:
        The rows of :func:`machines_report`.  A registered machine has
        the row of the last ping while its entry is as it was pinged;
        one registered or changed since has the status ``"checking"``
        and its host for ``ip`` (no name is looked up).  One that
        answered the last ping by refusing this daemon's owner
        (:func:`_machine_row`) has no row: the owner sees the machines
        that let the owner sign in.  It stays registered, for the
        machines to reach each other, and ``/machine remove`` takes it
        off.
    """
    pinged = {machine.name: (machine, row) for machine, row in _machines_cache}
    rows = []
    for machine in machines.load_machines():
        known = pinged.get(machine.name)
        if known is not None and known[0] == machine:
            row = known[1]
            if row["status"] == "refused":
                continue
        else:
            row = _registered_row(machine, machines.machine_host(machine), "checking", "")
        rows.append({**row, "label": machines.machine_label(machine)})
    return [_local_row(local_ip, local_port), *rows]


def _log_lost_and_found(
    before: list[tuple[machines.Machine, dict[str, Any]]],
    after: list[tuple[machines.Machine, dict[str, Any]]],
) -> None:
    """Log the machines that stopped answering since *before*, and those that answer again.

    A ping that fails leaves nothing else behind: its row is shown
    until the next ping replaces it, and who asks later why a machine
    was shown as unreachable has the log alone.  One line per change,
    so a machine that stays away is named once.

    Args:
        before: The machines of the ping before, each with its row.
        after: The machines of this ping, each with its row.
    """
    was = {machine.name: row["status"] for machine, row in before}
    for machine, row in after:
        if row["status"] == was.get(machine.name):
            continue
        if row["status"] == "unreachable":
            logger.warning("Machine %s does not answer its ping: %s", machine.name, row["error"])
        elif was.get(machine.name) == "unreachable":
            logger.info("Machine %s answers its ping again", machine.name)


def machines_report(
    local_ip: str, local_port: int, refresh: bool = False
) -> list[dict[str, Any]]:
    """Return the local machine and every registered machine with its status.

    The local row (first) describes this daemon at *local_ip*:*local_port*
    and is always reachable; its ``fingerprint`` is that of this
    machine's own key, for a person to compare with what another
    machine shows for this one.  The registered rows are pinged in
    parallel (each through its cached :class:`~kiss.agents.sorcar.machines.MachineLink`,
    whose backoff keeps an offline machine cheap) and cached for
    :data:`MACHINES_STATUS_TTL_SECONDS`, or :data:`MACHINES_DOWN_TTL_SECONDS`
    when a machine was unreachable; *refresh* pings again, and
    so does a registry that changed since the cached ping (a machine
    a ``/machine add`` task or the CLI registered, which never goes
    through :func:`machine_action`).  A machine that stopped answering
    since the ping before is logged with its reason, and so is one
    that answers again (:func:`_log_lost_and_found`).  Blocks for the
    slowest ping, so async callers run it in a thread.  What it returns
    is the registry as it is once the pings have ended
    (:func:`machines_listing`): a
    machine registered meanwhile is listed (``checking``) and one
    removed meanwhile is not, so a report that began before a change
    never takes that change off a page again.

    Args:
        local_ip: The address the local daemon is reached at.
        local_port: The local daemon's port.
        refresh: Ping again even when the cache is fresh.

    Returns:
        The rows of :func:`_machine_row` after the local one, each with
        ``label`` (what to call the machine,
        :func:`~kiss.agents.sorcar.machines.machine_label`, as of now:
        the machine's own host name for a machine registered by its
        address).
    """
    global _machines_cache, _machines_pinged_at, _machines_ping_started_at
    requested_at = time.monotonic()
    with _machines_lock:
        registered = machines.load_machines()
        ttl = (
            MACHINES_DOWN_TTL_SECONDS
            if any(row["status"] == "unreachable" for _machine, row in _machines_cache)
            else MACHINES_STATUS_TTL_SECONDS
        )
        if (
            time.monotonic() - _machines_pinged_at >= ttl
            or (refresh and _machines_ping_started_at < requested_at)
            or [machine for machine, _row in _machines_cache] != registered
        ):
            # Aged from when the pings ended, so a report queued behind a
            # round slower than the TTL is served it; a refresh is answered
            # only by a round that began after it was asked for, not by one
            # that heard the machines before (a machine stopped since, as
            # reachable).
            _machines_ping_started_at = time.monotonic()
            with ThreadPoolExecutor(max_workers=max(1, len(registered))) as pool:
                pinged = list(pool.map(_machine_row, registered))
            before, _machines_cache = _machines_cache, pinged
            _machines_pinged_at = time.monotonic()
            # Last: a log that cannot be written keeps no page from the new rows.
            _log_lost_and_found(before, pinged)
        return machines_listing(local_ip, local_port)


def machine_action(
    action: str, name: str, address: str = "", password: str = "", fingerprint: str = "",
) -> tuple[str, str]:
    """Apply a ``machineAction``: register a machine or remove one.

    Each action drops the cached report so the next
    :func:`machines_report` pings the new registry.  An ``add`` sends
    the users of this machine to the added one, which lets them sign
    in (:func:`kiss.server.users.machine_users`, each as the account of
    the provider that vouches for it here:
    :func:`kiss.server.users.machine_user_providers`).

    Args:
        action: ``"add"`` (register *name* at *address*, with the
            daemon *password* unless it is an SSH address),
            or ``"remove"``.
        name: The machine name (``add``: empty defaults to the host).
        address: The ``https://`` URL of the machine's daemon or
            ``user@host[:port]`` (``add``); the address the page
            listed for *name* (``remove``).
        password: The remote daemon's password (``add``), which is
            proved to the machine and neither sent nor stored.
        fingerprint: The fingerprint the page listed for *name*
            (``remove``): a machine that has the name by
            now and is not the one listed, by this and by *address*,
            is left as it is
            (:func:`~kiss.agents.sorcar.machines.not_the_machine`).
            Both empty from a caller that names the machine by name
            alone.

    Returns:
        The error text for the user (``""`` on success), and what a
        successful action did that the user has to know, in plain
        words: what an ``add`` did
        (:func:`~kiss.agents.sorcar.machines.added_summary`), or that a
        removed machine could not be told and still has this machine
        registered
        (:func:`~kiss.agents.sorcar.machines.removed_summary`); ``""`` otherwise.
    """
    global _machines_pinged_at
    info = ""
    try:
        if action == "add":
            info = machines.added_summary(machines.add_and_introduce(
                name.strip(), address.strip(), password, users.machine_users(), users.owner(),
                providers=users.machine_user_providers(),
            ))
        elif action == "remove":
            untold = machines.remove_and_tell(name.strip(), fingerprint, address)
            if untold is None:
                return f"no machine named {name.strip()!r}", ""
            if untold:
                info = machines.removed_summary(name.strip(), untold)
        elif action == "rename":  # an older page
            return machines.RENAME_REFUSED, ""
        else:
            return f"unknown action {action!r}", ""
    except machines.MachineError as exc:
        return str(exc), ""
    with _machines_lock:
        _machines_pinged_at = -math.inf
    return "", info


def machine_work_dirs(name: str, work_dir: str = "") -> dict[str, Any]:
    """Return the working directory of registered machine *name* and its recent ones.

    The bottom strip's WORKDIR drop-down of a tab bound to a machine
    lists that machine's directories, not this daemon's: this asks the
    machine's daemon for its ``configData`` (``getConfig``) -- after
    making *work_dir*, when given, its global working directory
    (``setWorkDir`` with ``reply: true``, which answers with the same
    ``configData`` once adopted).  ``recent_work_dirs`` is the
    machine's own list: the directories that still exist there, most
    recently selected first.  ``maxBudget`` is the machine's configured
    default task budget (``config.max_budget``): what a task submitted
    to the machine without a budget of its own runs under, which the
    Task Info line shows for a chat headed there before its task has
    settings; ``None`` when the machine's config names no finite one.

    Args:
        name: The registered machine (its name or host).
        work_dir: A directory of the machine to adopt first; "" to
            only read.

    Returns:
        ``{"machine": name, "workDir": ..., "recentWorkDirs": [{"path",
        "ts"}, ...], "maxBudget": <number or None>, "error": ""}``, or
        with ``error`` set (and the other fields empty) when the
        machine is not registered, is unreachable or refused.
    """
    reply: dict[str, Any] = {
        "machine": name, "workDir": "", "recentWorkDirs": [], "maxBudget": None, "error": "",
    }
    cmd: dict[str, Any] = {"type": "getConfig"}
    if work_dir:
        cmd = {"type": "setWorkDir", "workDir": work_dir, "reply": True}
    # With the machine's refusal for an answer (``errors``): one that
    # does not let this daemon's owner in says so at once.
    answer = _machine_reply(name, cmd, "configData", {}, errors=True)
    if "error" in answer:
        reply["error"] = answer["error"]
        return reply
    config = answer.get("config") or {}
    reply["workDir"] = str(config.get("work_dir") or "")
    reply["recentWorkDirs"] = [
        row for row in config.get("recent_work_dirs") or []
        if isinstance(row, dict) and isinstance(row.get("path"), str)
    ]
    budget = config.get("max_budget")
    if isinstance(budget, (int, float)) and not isinstance(budget, bool) and math.isfinite(budget):
        reply["maxBudget"] = budget
    return reply


MACHINE_WORKSPACE_REPLIES: dict[str, str] = {
    "listDir": "dirListing",
    "gitStatus": "gitStatus",
    "gitLog": "gitLog",
    "gitShow": "gitShow",
    "gitAction": "gitActionResult",
    "fsAction": "fsResult",
    "openFile": "fileContent",
    "saveFile": "fileSaved",
    "checkPaths": "pathsExist",
}
"""The workspace commands a registered machine answers for a tab bound to it, by reply type.

The remote webapp's Explorer, Source Control view, folder picker, file
editor and transcript file links of a tab whose tasks run on a machine
browse that machine's working directory: each of these commands, when
it carries ``machine``, is forwarded to the machine's daemon unchanged
(:func:`machine_workspace_reply`) instead of being served here.
"""


def machine_workspace_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward the workspace command *cmd* to registered machine *name* and return its reply.

    *cmd* is one of :data:`MACHINE_WORKSPACE_REPLIES`; it is sent to
    the machine's daemon as is, minus ``machine`` and this daemon's
    ``connId`` (its
    ``workDir``, ``path`` and ``tabId`` name a directory and a tab of
    the machine: the tab runs there under the same id, see
    :mod:`kiss.server.remote_tabs`), and the reply comes back stamped
    with the machine so the client can tell it from this daemon's.

    Returns:
        The machine's reply, or one of the expected type carrying the
        ``error`` (and the command's ``path``, ``token`` and ``tabId``)
        when the machine is not registered or unreachable.
    """
    reply_type = MACHINE_WORKSPACE_REPLIES[str(cmd["type"])]
    refused: dict[str, Any] = {k: cmd[k] for k in ("path", "token", "tabId") if k in cmd}
    if reply_type == "dirListing":
        refused["entries"] = []
    # A Git action waits there for the repository's lock (an auto-commit
    # may hold it for minutes) and then runs git and its hooks, and a
    # file action pastes, deletes or searches as much as the folder
    # holds: their replies are waited for MACHINE_COMMIT_TIMEOUT (a
    # timed-out reply would be lost, the page told "did not answer" while
    # the action completes there, and the machine backed off as down), on
    # a link lane of their own so the Explorer's other requests (and a
    # submit to the machine) do not queue behind them.
    timeout, lane = machines.REQUEST_TIMEOUT, ""
    if reply_type in ("gitActionResult", "fsResult"):
        timeout, lane = MACHINE_COMMIT_TIMEOUT, "actions"
    return _machine_reply(name, cmd, reply_type, refused, timeout=timeout, lane=lane)


MACHINE_SETTINGS_REPLIES: dict[str, str] = {
    "getConfig": "configData",
    "saveConfig": "configData",
    "getMyModels": "myModelsData",
    "getClaudeCodeStatus": "claudeCodeStatus",
    "getClaudeCodeUsage": "claudeCodeUsage",
    "getCodexStatus": "codexStatus",
    "startCodexLogin": "codexLogin",
    "getTunnelStatus": "tunnelStatus",
    "setTunnelMode": "tunnelStatus",
    "startTunnelLogin": "tunnelLogin",
    "cancelTunnelLogin": "tunnelStatus",
    "tunnelLogout": "tunnelStatus",
    "saveMyModel": "myModelsData",
    "deleteMyModel": "myModelsData",
}
"""The settings commands a registered machine answers for the settings sheet, by reply type.

The remote webapp's settings sheet opens for the machine the bottom
strip shows: each of these commands, when it carries ``machine``, is
forwarded to that machine's daemon (:func:`machine_settings_reply`),
so the form shows and saves that machine's config, API keys, custom
models and tunnel (its "Access my machine from the Internet" subpanel)
instead of this daemon's.  ``getClaudeCodeUsage`` is the model
picker's: the Claude plan a ``cc/`` model bills is the one its machine's
``claude`` is logged in to.
"""


def machine_settings_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward the settings command *cmd* to registered machine *name* and return its reply.

    *cmd* is one of :data:`MACHINE_SETTINGS_REPLIES`; it is sent to the
    machine's daemon minus ``machine`` and this daemon's ``connId``.
    The reply comes back stamped ``machine`` and ``forwarded`` so the
    client can tell it from this daemon's own ``configData`` (whose
    ``machine`` is this daemon's host name).

    Returns:
        The machine's reply, or one of the expected type carrying the
        ``error`` when the machine is not registered, unreachable, or
        rejected a save (its daemon then answers with an ``error``
        frame instead, which the link does not wait for).  A
        ``saveConfig`` reply says in ``notice`` which of the command's
        defaults the machine did not adopt (:func:`_refused_defaults`).
    """
    reply_type = MACHINE_SETTINGS_REPLIES[str(cmd["type"])]
    # The machine's device login answers once its CLI printed the code,
    # up to _CODEX_LOGIN_TIMEOUT_SECONDS later, its tunnel server sign-in
    # likewise, up to _TUNNEL_LOGIN_TIMEOUT_SECONDS later, and its CLI
    # status probes once the CLI answered, up to
    # _CLI_STATUS_TIMEOUT_SECONDS later:
    # their replies are waited for that long, each kind on a link lane of
    # its own so the sheet's other requests (and a submit to the machine)
    # do not queue behind them.  A save that names a default model is
    # answered once the machine has asked the SEA of that name whether it
    # is a model, up to _SAVE_CONFIG_REPLY_SECONDS later (a machine with
    # an older daemon: once it has listed its models): given up on
    # before, a save the machine had applied was reported as unanswered.
    timeout, lane = machines.REQUEST_TIMEOUT, ""
    if reply_type == "codexLogin":
        timeout, lane = timeout + _CODEX_LOGIN_TIMEOUT_SECONDS, "login"
    elif reply_type == "tunnelLogin":
        timeout, lane = timeout + _TUNNEL_LOGIN_TIMEOUT_SECONDS, "login"
    elif reply_type in ("claudeCodeStatus", "claudeCodeUsage", "codexStatus"):
        timeout, lane = timeout + _CLI_STATUS_TIMEOUT_SECONDS, "status"
    elif cmd["type"] == "saveConfig":
        timeout += _SAVE_CONFIG_REPLY_SECONDS
    reply = _machine_reply(
        name, cmd, reply_type, {}, errors=True, timeout=timeout, lane=lane, forwarded=True,
    )
    # Imported here, not at the top: ``commands`` imports this module
    # (through ``pr_flow``).
    from kiss.server.commands import request_generation

    if "error" in reply:
        # ``myModelsData`` answers a read, a save and a delete alike: the
        # page is told which of them failed (``command``), and for a save
        # the number it stamped it with (the link's own was dropped), so
        # the refusal brings back that save's draft and no other.
        reply["command"] = cmd["type"]
        if generation := request_generation(cmd):
            reply["generation"] = generation
    if reply_type in ("tunnelStatus", "tunnelLogin", "claudeCodeStatus", "codexStatus"):
        # As this daemon's own statuses do: the sheet tells the answers
        # to its reads by the number each repeats (its own poll or click
        # number, not the link's), and a status that repeats none from a
        # daemon older than the echo.  The sheet must never open a
        # browser for a superseded login.
        reply["generation"] = request_generation(cmd)
    if cmd["type"] == "saveConfig":
        notice = _refused_defaults(cmd.get("config"), reply.get("config"))
        if notice:
            reply["notice"] = notice
    return reply


def _refused_defaults(asked: Any, stored: Any) -> str:
    """Return what a machine did not adopt of the defaults a ``saveConfig`` asked it for.

    A daemon refuses a ``work_dir`` that is no folder it can run tasks
    in and a ``default_model`` it does not offer, saves the rest and
    tells the saving connection with a ``notice`` frame
    (``_cmd_save_config``).  A link waits for the ``configData`` and
    skips that frame, so the refusal is read off the reply, whose
    ``config`` names the folder and the model the machine kept.

    Args:
        asked: The ``config`` of the forwarded ``saveConfig``.
        stored: The ``config`` of the machine's reply; none when the
            machine did not answer.

    Returns:
        The refusals as one text for the user, ``""`` when the machine
        adopted what it was asked for.
    """
    if not isinstance(asked, dict) or not isinstance(stored, dict):
        return ""
    refused = []
    work_dir, model = asked.get("work_dir"), asked.get("default_model")
    if work_dir and stored.get("work_dir") != work_dir:
        refused.append(
            f"{work_dir} cannot be used as the working directory;"
            f" keeping {stored.get('work_dir')}."
        )
    if model and stored.get("default_model") != model:
        refused.append(f'No model is available under the name "{model}".')
    return " ".join(refused)


MACHINE_PANEL_REPLIES: dict[str, str] = {
    "getCronJobs": "cronJobs",
    "cronAction": "cronJobs",
    "getMachines": "machines",
    "machineAction": "machines",
    "getAppsStatus": "appsStatus",
    "appAction": "appsStatus",
    "getSkills": "skills",
    "searchSkills": "skillSearch",
    "installSkill": "skillInstall",
    "deleteSkill": "skillDelete",
    "getPackages": "packages",
    "searchPackages": "packageSearch",
    "installPackage": "packageInstall",
    "deletePackage": "packageDelete",
    "getSpendReport": "spendReport",
    "getRecommendations": "recommendations",
}
"""The sidebar subpanel commands a registered machine answers, by reply type.

The remote webapp's Schedule, Apps, Skills, Spend and
Recommendations subpanels show the machine the bottom strip's
drop-down has picked: each of these commands, when it carries
``machine``, is forwarded to that machine's daemon
(:func:`machine_panel_reply`), so the subpanels list (and the Schedule,
Apps and Skills ones edit) that machine's cron jobs, app sign-ins,
skills, extensions, plugins, spend and recommendations instead of this
daemon's, and ``getMachines`` and ``machineAction`` list and edit the
machines registered there.
"""

_PANEL_EMPTY_FIELDS: dict[str, dict[str, Any]] = {
    "cronJobs": {"jobs": []},
    "machines": {"machines": []},
    "appsStatus": {"apps": []},
    "skills": {"skills": []},
    "skillSearch": {"results": []},
    "skillInstall": {"status": "error", "name": "", "message": "", "findings": []},
    "skillDelete": {"ok": False, "message": ""},
    "packages": {"packages": []},
    "packageSearch": {"results": []},
    "packageInstall": {"status": "error", "name": "", "message": "", "findings": []},
    "packageDelete": {"ok": False, "message": ""},
    "spendReport": {},
    "recommendations": {"generatedAt": 0, "tasks": []},
}
# What a reply of the Skills panel (its Skills, Extensions and Plugins
# tabs) names of its command, so that the page can tell which request,
# row or tab it answers: the command's fields of these names.
_SKILL_PANEL_ECHOES: dict[str, tuple[str, ...]] = {
    "getSkills": ("workDir",),
    "searchSkills": ("query",),
    "installSkill": ("id",),
    "deleteSkill": ("name", "source"),
    "getPackages": ("kind",),
    "searchPackages": ("kind", "query"),
    "installPackage": ("kind", "id"),
    "deletePackage": ("kind", "name"),
}


def named_work_dir(cmd: dict[str, Any]) -> dict[str, str]:
    """Return what a ``skillDelete`` reply repeats of the folder its ``deleteSkill`` *cmd* names.

    The page shows the skills of one folder and drops the answer to a
    delete it sent for another, so every ``skillDelete`` says which
    folder it is about: this daemon's own reply, a machine's, and the
    one built here for a machine that is unknown, unreachable or
    refused the command.

    Args:
        cmd: The ``deleteSkill`` command.

    Returns:
        ``{"workDir": ...}`` with the command's ``workDir`` as it is
        written there; ``{}`` for a command that has none (one that
        is no string is none).
    """
    named = cmd.get("workDir")
    return {"workDir": named} if isinstance(named, str) else {}


def _panel_echo(cmd: dict[str, Any]) -> dict[str, Any]:
    """Return what a reply to the subpanel command *cmd* repeats of it.

    The page tells by these fields which request, row or tab a reply
    answers: a ``cronAction``'s ``action`` and ``jobId``, a
    ``machineAction``'s ``action`` and ``name``, an ``appAction``'s
    ``action``, ``app`` and ``account`` (``default`` when it names
    none, see :func:`action_account`), what
    :data:`_SKILL_PANEL_ECHOES` lists for a command of the Skills panel
    (a ``deleteSkill``'s ``workDir`` as :func:`named_work_dir` has it),
    a ``getAppsStatus``'s ``refresh`` (true or false: the reply to a
    refresh ends the page's wait for the re-probe, a cached poll's does
    not, and a reply without the field is an older daemon's), a list's
    ``listGeneration`` (:func:`list_echo`) and the ``generation`` of a
    save or a search.
    """
    # Imported here, not at the top: ``commands`` imports this module
    # (through ``pr_flow``).
    from kiss.server.commands import request_generation

    echo: dict[str, Any] = {}
    if cmd["type"] == "cronAction":
        echo = {"action": str(cmd.get("action") or ""), "jobId": str(cmd.get("jobId") or "")}
    elif cmd["type"] == "machineAction":
        echo = {"action": str(cmd.get("action") or ""), "name": str(cmd.get("name") or "")}
    elif cmd["type"] == "appAction":
        echo = {
            "action": str(cmd.get("action") or ""), "app": str(cmd.get("app") or ""),
            "account": action_account(cmd),
        }
    elif cmd["type"] in _SKILL_PANEL_ECHOES:
        named = ((field, cmd.get(field)) for field in _SKILL_PANEL_ECHOES[cmd["type"]])
        echo = {field: value if isinstance(value, str) else "" for field, value in named}
        if cmd["type"] == "deleteSkill":
            echo.update(named_work_dir(cmd))
    elif cmd["type"] == "getAppsStatus":
        echo = {"refresh": bool(cmd.get("refresh"))}
    if cmd["type"] in ("getSkills", "getPackages"):
        echo.update(list_echo(cmd))
    if cmd["type"] in ("cronAction", "machineAction", "searchSkills", "searchPackages"):
        # The page is answered with the generation it stamped its save
        # or its search with, so it tells two of them apart whatever
        # the order of their replies (two searches may ask for the same
        # text), also when the reply is a failure built here.  0 for
        # none or a malformed one, as this daemon's own replies have
        # it.
        echo["generation"] = request_generation(cmd)
    return echo


def list_echo(cmd: dict[str, Any]) -> dict[str, int]:
    """Return what a Skills subpanel list repeats of the command *cmd* it answers.

    The ``listGeneration`` the page stamps the lists it asks for while
    its refresh button waits (that of the install whose list follows
    it too): the button waits for the list of its own generation or a
    later one, not for a list asked before it.  0 for a command that
    carries none; a list without the field is an older daemon's.

    Args:
        cmd: The ``getSkills``, ``getPackages`` or ``installSkill`` command.

    Returns:
        ``{"listGeneration": n}``.
    """
    from kiss.server.commands import request_generation

    return {"listGeneration": request_generation(cmd, "listGeneration")}


def refused_panel_reply(cmd: dict[str, Any], error: str) -> dict[str, Any]:
    """Return the reply that tells the panel of the subpanel command *cmd* that it was refused.

    A command of :data:`MACHINE_PANEL_REPLIES` that this daemon turns
    down (one that is not the owner's, of a panel that is the owner's)
    is answered as a machine that refused it is
    (:func:`machine_panel_reply`): with the empty reply of the
    command's type, which names what the command named and carries
    *error*.  The panel shows the reason where it shows its list.  An
    ``error`` event would put it in the chat, once for every panel a
    page loads.

    Args:
        cmd: The refused command.
        error: The reason, as the sender reads it.

    Returns:
        The reply; the failure of an install or of a delete is also
        its ``message``.
    """
    reply_type = MACHINE_PANEL_REPLIES[str(cmd["type"])]
    reply = {
        "type": reply_type, **_PANEL_EMPTY_FIELDS[reply_type], **_panel_echo(cmd), "error": error,
    }
    if "message" in reply:
        reply["message"] = error
    return reply


def _unsent_app_action(name: str, account: str, timeout: float) -> str:
    """Return why an ``appAction`` on *account* is not sent to registered machine *name*.

    A daemon from before an app had accounts reads no account off the
    command and acts on its one account, ``default``.  So before an
    action on any other account the machine is asked for its apps, on
    the lane the action travels on, and is sent the action only when
    they name their accounts.

    Args:
        name: The registered machine.
        account: The account the action names (:func:`action_account`).
        timeout: Seconds the machine's apps are waited for.

    Returns:
        ``""`` when the action is the machine's to take: it is on
        ``default``, or an app of the machine names its accounts.  Else
        the error for the user: why the machine did not answer, or
        that it lists no accounts.
    """
    if account == channel_accounts.DEFAULT:
        return ""
    status = _machine_reply(
        name, {"type": "getAppsStatus"}, "appsStatus", {},
        errors=True, timeout=timeout, lane="appAction",
    )
    if "error" in status:
        return str(status["error"])
    if any("accounts" in app for app in status.get("apps", [])):
        return ""
    return (
        f"{name} lists no accounts of its connectors, as an older version does: nothing was"
        f' done to the account "{account}" there.'
    )


def machine_panel_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward the subpanel command *cmd* to registered machine *name* and return its reply.

    *cmd* is one of :data:`MACHINE_PANEL_REPLIES`; it is sent to the
    machine's daemon minus ``machine`` and this daemon's ``connId``.
    The reply comes back stamped ``machine`` and ``forwarded`` so the
    client can tell it from this daemon's own, and drop one for a
    machine it no longer shows.  An ``appAction`` on an account other
    than ``default`` is sent only to a machine that keeps accounts
    (:func:`_unsent_app_action`).

    Returns:
        The machine's reply, or an empty one of the expected type
        (no jobs, machines, apps or tasks) carrying the ``error`` when
        the machine is not registered, unreachable, or refused the
        command with an ``error`` frame.  Either names a
        ``cronAction``'s ``action`` and ``jobId``, a
        ``machineAction``'s ``action`` and ``name``, an
        ``appAction``'s ``action``, ``app`` and ``account`` or a
        ``searchSkills``'s ``query``, and echoes the command's
        ``generation`` (0 when it had none or one that is no number),
        as this daemon's own replies do.  A reply of the Skills panel
        names what :data:`_SKILL_PANEL_ECHOES` lists for its command (a
        ``skills`` the ``workDir`` of its ``getSkills``, "" for none; a
        ``packages`` the ``kind``; an install the ``id``) and has every
        field the page reads; a ``skillDelete`` also names the
        ``workDir`` of its ``deleteSkill``, and none when that had none
        (:func:`named_work_dir`); an install or a delete that failed
        here has the status ``error`` (``ok`` false) and repeats the
        error as its ``message``.
    """
    reply_type = MACHINE_PANEL_REPLIES[str(cmd["type"])]
    echo = _panel_echo(cmd)
    refused = {**_PANEL_EMPTY_FIELDS[reply_type], **echo}
    # The machine's app probe is a subprocess of up to
    # PROBE_PROCESS_TIMEOUT_SECONDS, and its machines reply waits for its
    # own pings: the reply is waited for that long, not the link's usual
    # few seconds (a timed-out reply would be lost, the panel shown "did
    # not answer" and the machine backed off as down).  The subpanels'
    # polls travel on a link lane of their own, so that wait holds up no
    # submit, settings or Explorer request.
    timeout = machines.REQUEST_TIMEOUT
    lane = "panels"
    if cmd["type"] == "appAction":
        # A disconnect runs a subprocess of the same bound before the
        # probe: on a lane of its own, so that no poll waits for it.
        timeout += 2 * PROBE_PROCESS_TIMEOUT_SECONDS
        lane = "appAction"
        unsent = _unsent_app_action(name, echo["account"], timeout)
        if unsent:
            return {
                **refused, "type": reply_type, "error": unsent, "machine": name, "forwarded": True,
            }
    elif reply_type == "appsStatus":
        timeout += PROBE_PROCESS_TIMEOUT_SECONDS
    elif reply_type == "machines":
        timeout += _MACHINES_REPLY_SECONDS
    elif reply_type in _SKILL_REPLY_SECONDS:
        # A search of the registry takes seconds and an install
        # minutes: each on a link lane of its own, so that no other
        # subpanel's poll (nor a search during an install) waits for it.
        timeout += _SKILL_REPLY_SECONDS[reply_type]
        lane = reply_type
    reply = _machine_reply(
        name, cmd, reply_type, refused,
        errors=True, timeout=timeout, lane=lane, forwarded=True,
    )
    # The machine's reply may not name them: an older daemon's, or the
    # changed registry a machine pushes to every connection after a
    # ``machineAction`` (this link's too), which may come before the
    # action's own reply and is the action's outcome all the same.
    # Nor the page's generation: the link stamped the command with one
    # of its own, which the machine echoed and ``_machine_reply``
    # dropped.
    reply.update(echo)
    if cmd["type"] in _SKILL_PANEL_ECHOES:
        # A machine that refused the command (a daemon from before the
        # Skills subpanel or before its Extensions and Plugins tabs)
        # answered with an ``error`` alone: the reply still has every
        # field the page reads, and the failure of an install or of a
        # delete is its ``message``.
        reply = {**refused, **reply}
        if "message" in refused and "error" in reply:
            reply["message"] = reply["error"]
    return reply


def machine_task_update_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward a page's ``getTaskUpdate`` *cmd* to registered machine *name*.

    The chat's Task Info line polls for the update of the task
    running in the visible tab.  A tab bound to a machine
    (:mod:`kiss.server.remote_tabs`) runs its tasks there under the
    same tab id, so the machine's daemon owns the update (it runs the
    update agent, holds the report and answers the poll's
    ``knownSig``/``refresh`` as it would for its own chat page); the
    command is sent to it minus ``machine`` and this daemon's
    ``connId``, on the ``panels`` link lane the sidebar subpanels' polls
    use, so a submit to the machine never waits behind it.  The reply
    comes back stamped ``machine``.  The pages of this daemon share
    that link, and the machine keeps a page's word about its screen
    (``visible``) under the page that said it: ``viewer`` names the
    page, by its connection here.

    Returns:
        The machine's ``taskUpdate``, or an ``exists: false`` one (the
        subpanel hides, as for a tab without a running task) carrying
        the command's ``tabId`` and ``token``, no estimate and the
        ``error`` when the machine is not registered or unreachable.
    """
    refused: dict[str, Any] = {k: cmd[k] for k in ("tabId", "token") if k in cmd}
    refused.update({
        "taskId": "", "exists": False, "sig": "", "content": "",
        "etaAt": 0, "etaLowAt": 0, "etaHighAt": 0, "etaAskedAt": 0,
    })
    cmd = {**cmd, "viewer": str(cmd.get("connId") or "")}
    return _machine_reply(name, cmd, "taskUpdate", refused, lane="panels")


def machine_task_tags_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward the Task Info line's ``getTaskTags`` / ``setTaskTags`` *cmd* to machine *name*.

    The task a tab bound to a machine shows is a row of that machine's
    history database, and so are its tags: the machine's daemon reads
    and stores them.  The command goes on the ``panels`` link lane, as
    the panel's Task update poll does, so a submit to the machine
    never waits behind it.

    Returns:
        The machine's ``taskTags`` stamped ``machine``.  When the
        machine is not registered, unreachable, or answered with an
        ``error`` frame, a ``taskTags`` of the command's ``taskId``
        that lists no ``tags`` and carries the ``error``: the page
        leaves its Tags row as it is for one.  A daemon from before
        the Tags row answers "Unknown command" that way: taken as its
        answer, it neither counts the machine as down nor reaches the
        transcript.
    """
    refused = {"taskId": str(cmd.get("taskId") or "")}
    reply = _machine_reply(name, cmd, "taskTags", refused, errors=True, lane="panels")
    return {**refused, **reply}


def machine_task_budget_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward the Task Info line's ``setTaskBudget`` *cmd* to machine *name*.

    The task a tab bound to a machine shows runs on that machine: its
    daemon gives the task's agent the new budget.  The command goes on
    the ``panels`` link lane, as the panel's Tags row does.

    Returns:
        The machine's ``taskBudget`` stamped ``machine``.  When the
        machine is not registered, unreachable, or answered with an
        ``error`` frame (a daemon from before the editable budget
        answers "Unknown command" that way), a ``taskBudget`` of the
        command's ``taskId`` with no budget (``maxBudget`` ``None``)
        that carries the ``error``.
    """
    refused = {"taskId": str(cmd.get("taskId") or ""), "maxBudget": None}
    reply = _machine_reply(name, cmd, "taskBudget", refused, errors=True, lane="panels")
    return {**refused, **reply}


def machine_replay_image_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward a chat page's ``getReplayImage`` *cmd* to registered machine *name*.

    A tab bound to a machine shows the machine's transcript, replayed
    over the tab's stream with its pictures left out as ``lazy``
    handles; the machine's daemon holds the pictures, so it answers
    the page's fetch of one.  The command goes on the ``panels`` link
    lane, like the other per-view fetches, so a submit to the machine
    never waits behind it.

    Returns:
        The machine's ``replayImage``, or one with ``error`` (the page
        marks the picture unavailable) carrying the command's
        ``taskId``, ``index`` and ``token`` when the machine is not
        registered or unreachable.
    """
    refused: dict[str, Any] = {k: cmd[k] for k in ("taskId", "index", "token") if k in cmd}
    return _machine_reply(name, cmd, "replayImage", refused, lane="panels")


def machine_brand_logos_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward a chat page's ``getBrandLogos`` *cmd* to registered machine *name*.

    The welcome screen of a chat whose tasks run on a machine shows
    the brand installed there; its two pictures are on the machine, so
    its daemon answers (:func:`~kiss.server.machine_brand.brand_logos`).
    The command goes on the ``panels`` link lane, like the other
    fetches of a view, so a submit to the machine never waits behind it.

    Returns:
        The machine's ``brandLogos`` stamped ``machine``, or one with
        ``error`` and no picture (the page keeps the pictures hidden)
        when the machine is not registered, unreachable or does not
        know the command.
    """
    return _machine_reply(name, cmd, "brandLogos", {}, errors=True, lane="panels")


def machine_load_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward the Machines pane's ``getMachineLoad`` *cmd* to registered machine *name*.

    A machine measures its own load, so its daemon answers
    (:func:`~kiss.server.machine_load.load_reply`).  The command goes
    on the ``panels`` link lane, like every poll of a side panel, so a
    submit to the machine never waits behind it.

    Returns:
        The machine's ``machineLoad`` stamped ``machine``, or one with
        ``error`` and no sample when the machine is not registered,
        unreachable or does not know the command.  The reply of a
        registered machine is stamped its ``fingerprint`` and
        ``address`` too: a reply that comes after the machine was
        replaced by another one of its name is not the new one's load.
    """
    return _machine_reply(
        name, cmd, "machineLoad", {"samples": []}, errors=True, lane="panels", identify=True,
    )


def machine_task_events_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward a chat page's ``getTaskEvents`` *cmd* to registered machine *name*.

    A tab bound to a machine shows the machine's transcript, which a
    page that loads transcripts in pieces is sent without the panels
    it shows folded; the machine's daemon holds their events, so it
    answers the page's fetch of a piece.  The command goes on an
    ``events`` link lane of its own: the reader is waiting for the
    panel they just opened, and on the ``panels`` lane the fetch waited
    for the subpanels' polls, which a click on a machine's chat sends
    again (its app probe alone takes most of a second).  The lane's
    socket is opened by the first fetch, which waits for its handshake
    and login, and is kept from then on.

    Returns:
        The machine's ``taskEventsPiece``, or one with ``error`` (the
        page lets the reader try again) carrying the command's
        ``taskId``, ``seg`` and ``token`` when the machine is not
        registered or unreachable.
    """
    refused: dict[str, Any] = {k: cmd[k] for k in ("taskId", "seg", "token") if k in cmd}
    return _machine_reply(name, cmd, "taskEventsPiece", refused, lane="events")


def machine_task_timeline_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward a chat page's ``getTaskTimeline`` *cmd* to registered machine *name*.

    A tab bound to a machine runs its task there: the machine's
    history holds the task and its sub-agents, so its daemon draws the
    chart the Timeline line of compact mode shows.  The command goes on
    the ``panels`` link lane, like the other fetches of a view, so a
    submit to the machine never waits behind it.

    Returns:
        The machine's ``taskTimeline``, or one with ``error`` (the
        line says so) carrying the command's ``taskId`` and ``token``
        when the machine is not registered or unreachable.
    """
    refused: dict[str, Any] = {k: cmd[k] for k in ("taskId", "token") if k in cmd}
    return _machine_reply(name, cmd, "taskTimeline", refused, lane="panels")


def machine_share_tasks_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward a chat page's ``shareChatTasks`` *cmd* to registered machine *name*.

    A tab bound to a machine shows that machine's chat, whose
    persisted tasks (and their sub-agents' transcripts) are in the
    machine's history database: the share export asks it, on the
    ``panels`` link lane like the other per-view fetches, so a submit
    to the machine never waits behind the megabytes a reply may hold.

    Returns:
        The machine's ``share_tasks`` reply stamped ``machine``, or an
        empty one (no tasks, not truncated) carrying the ``error`` and
        the command's ``tabId``, ``chatId`` and ``token`` when the
        machine is not registered or unreachable; the page then reports
        the share failed instead of exporting this daemon's history of
        the chat.
    """
    refused: dict[str, Any] = {k: cmd[k] for k in ("tabId", "chatId", "token") if k in cmd}
    refused.update({"tasks": [], "truncated": False})
    return _machine_reply(name, cmd, "share_tasks", refused, lane="panels")


FILES_INDEX_WAIT = 60.0
"""Seconds a forwarded ``getFiles`` keeps asking while the machine indexes the folder."""

_FILES_POLL_INTERVALS = (0.2, 2.0)
"""First and longest pause between two asks of a forwarded ``getFiles`` (doubling)."""


def machine_files_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward the ``@``-mention picker's ``getFiles`` to registered machine *name*.

    A tab whose tasks run on a machine mentions that machine's files,
    so its picker lists them, not this daemon's.  The machine answers a
    folder it has never indexed with an empty ``loading`` list at once
    and sends the real list when its scan is done; a link request reads
    one reply, so the command is asked again, at growing intervals,
    until the list is ready or :data:`FILES_INDEX_WAIT` seconds have
    passed (the page asks again on the ``loading`` reply it then
    gets).  A list echoing another ``prefix`` or ``tabId`` is asked
    past as well: it answers an earlier request on the shared link
    (the list its scan sent after the request had returned
    ``loading``), and the page would drop it.

    Returns:
        The machine's ``files`` reply stamped ``machine``, or an empty
        one carrying the ``error`` (and the command's ``prefix`` and
        ``tabId``, which the page matches the reply with) when the
        machine is not registered or unreachable.
    """
    refused: dict[str, Any] = {k: cmd[k] for k in ("prefix", "tabId") if k in cmd}
    refused["files"] = []
    deadline = time.monotonic() + FILES_INDEX_WAIT
    pause, longest = _FILES_POLL_INTERVALS
    while True:
        reply = _machine_reply(name, cmd, "files", refused)
        late = any(k in reply and reply[k] != cmd.get(k) for k in ("prefix", "tabId"))
        if not (reply.get("loading") or late) or time.monotonic() >= deadline:
            return reply
        time.sleep(pause)
        pause = min(pause * 2, longest)


def machine_file_usage(name: str, cmd: dict[str, Any]) -> None:
    """Forward ``recordFileUsage`` to registered machine *name*.

    The machine counts the mention picked for it, so its picker ranks
    the file ``frequent``.  The command has no reply; the count is lost
    when the machine is not registered or unreachable.
    """
    reply = _machine_reply(name, cmd, "", {})
    if "error" in reply:
        logger.info("mention usage not counted on %s: %s", name, reply["error"])


def machine_recommendation_clicked(name: str, cmd: dict[str, Any]) -> None:
    """Forward ``recommendationClicked`` to registered machine *name*.

    The machine records the click on a suggestion of its own list
    (:func:`recommendation_clicked`), for its next ``/recommendations``
    run.  The command has no reply; the click is lost when the machine
    is not registered or unreachable.
    """
    reply = _machine_reply(name, cmd, "", {})
    if "error" in reply:
        logger.info("recommendation click not recorded on %s: %s", name, reply["error"])


def machine_recommendation_seen(name: str, cmd: dict[str, Any]) -> None:
    """Forward ``recommendationSeen`` to registered machine *name*.

    The machine deletes the suggestion from its own list
    (:func:`recommendation_seen`).  The command has no reply; the
    suggestion stays when the machine is not registered or unreachable.
    """
    reply = _machine_reply(name, cmd, "", {})
    if "error" in reply:
        logger.info("shown recommendation not deleted on %s: %s", name, reply["error"])


MACHINE_HISTORY_WRITES = (
    "setFavorite", "setChatSummary", "setChatFavorite", "setPinned", "setChatPinned",
    "deleteTask", "deleteChat",
)
"""The CHATS-panel writes a registered machine applies to its own history.db.

A history row of a remote machine lives in that machine's database:
its favourite star and pin, its chat's retyped title, star and pin and
its delete button send the command stamped ``machine``
(:func:`machine_history_write`)."""


def machine_history_write(name: str, cmd: dict[str, Any]) -> dict[str, Any] | None:
    """Forward the CHATS-panel write *cmd* to registered machine *name*.

    *cmd* is one of :data:`MACHINE_HISTORY_WRITES`.  It goes on the
    machine's default link lane, the one :func:`machines.fetch_history`
    reads the history on, and the machine runs a connection's commands
    in order: the refetch that follows sees the write.  A delete waits
    for the machine's ``historyDeleted`` answer, whose ``refused``
    names a refusal (a task it would remove is running).  The other
    writes have no reply.  A write the machine does not carry out for
    the user (it does not let them in, the row is not theirs) is
    answered with an ``error`` frame, a delete's as well, and the
    notice says it in the machine's words.  The link reads what the
    machine says of this write, and of no command sent before it on
    the lane (*taken* of
    :meth:`~kiss.agents.sorcar.machines.MachineLink.request`): a
    write that has no reply returns when the machine has taken it,
    which lasts no longer than the machine takes.

    Returns:
        ``None`` once the write is done, or a ``notice`` for the
        requesting tab: the machine's refusal, or that the machine
        could not be reached.
    """
    deletes = cmd["type"] in ("deleteTask", "deleteChat")
    reply = _machine_reply(
        name, cmd, "historyDeleted" if deletes else "", {}, errors=True, taken=True,
    )
    if "error" in reply:
        text = f"Could not update the history on {name}: {reply['error']}"
    elif reply.get("refused"):
        text = f"{name}: {reply['refused']}"
    else:
        return None
    return {"type": "notice", "text": text, "tabId": str(cmd.get("tabId") or "")}


MACHINE_PROJECT_WRITES = ("saveProject", "deleteProject", "setProjectPinned", "setChatProject")
"""The project commands a registered machine applies to its own history.db.

A project is its machine's: that machine's database holds it and the
chats in it, and its settings stand over that machine's own.  A page
that saves, pins or deletes a project of a registered machine, or
moves a chat of that machine into or out of one, sends the command
stamped ``machine`` (:func:`machine_project_write`); a ``getProjects``
so stamped lists the machine's projects
(:func:`machine_projects_reply`)."""


def machine_projects_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Forward the ``getProjects`` *cmd* to registered machine *name* and return its reply.

    Returns:
        The machine's ``projects``: its projects as the user may see
        them and, as ``chatProjects``, the project of every chat that
        is in one.  When the machine is not registered, unreachable or
        does not answer the user, a ``projects`` that lists nothing
        and carries the ``error``.  Either is stamped ``machine`` and
        ``forwarded``.
    """
    return _machine_reply(name, cmd, "projects", {}, errors=True, forwarded=True)


def machine_project_write(name: str, cmd: dict[str, Any]) -> dict[str, Any] | None:
    """Forward the project write *cmd* to registered machine *name*.

    *cmd* is one of :data:`MACHINE_PROJECT_WRITES`.  It goes on the
    machine's default link lane, as a write of the CHATS panel does
    (:func:`machine_history_write`), and the machine runs a
    connection's commands in order: the lists asked for after it see
    the write.  The machine answers a save (``projectSaved``, or
    ``projectError`` for one it does not make).  The other writes have
    no reply: the link reads what the machine says of the write
    between two ``ping``s (*taken* of
    :meth:`~kiss.agents.sorcar.machines.MachineLink.request`), an
    ``error`` frame for one it does not carry out for the user.

    Returns:
        What the page that sent the write awaits, stamped ``machine``.
        A save: the machine's ``projectSaved`` or ``projectError``; a
        ``projectError`` naming the save (``requestId``) when the
        machine could not be reached or refused the command.  A move
        of a chat: the ``chatProject`` that confirms it (the machine
        tells its own pages, not this daemon), or the ``error`` that
        refuses it, named as this daemon's is
        (``commands.refusal_event``: ``code``, ``chatId``, ``moveId``).
        A pin or a delete: ``None``, or a ``notice`` for the
        requesting tab, as for a write of the CHATS panel.
    """
    kind = str(cmd["type"])
    if kind == "saveProject":
        reply = _machine_reply(name, cmd, "projectSaved", {}, errors=True, also="projectError")
        if "error" not in reply:
            return reply
        project = cmd.get("project")
        return {
            "type": "projectError",
            "id": str(project.get("id") or "") if isinstance(project, dict) else "",
            "requestId": str(cmd.get("requestId") or ""),
            "text": str(reply["error"]),
            "machine": name,
        }
    reply = _machine_reply(name, cmd, "", {}, errors=True, taken=True)
    failure = str(reply.get("error") or "")
    if kind != "setChatProject":
        if not failure:
            return None
        text = f"Could not update the project on {name}: {failure}"
        return {"type": "notice", "text": text, "tabId": str(cmd.get("tabId") or "")}
    event: dict[str, Any] = {"chatId": str(cmd.get("chatId") or ""), "machine": name}
    if failure:
        event.update(type="error", text=failure, code="chat_project_refused")
    else:
        event.update(type="chatProject", projectId=str(cmd.get("projectId") or ""))
    move_id = cmd.get("moveId")
    if isinstance(move_id, str) and move_id:
        event["moveId"] = move_id
    return event


def machine_models_reply(name: str, cmd: dict[str, Any]) -> dict[str, Any] | None:
    """Forward the model picker's ``getModels`` / ``selectModel`` *cmd* to machine *name*.

    The chat input's model picker is the picker of the machine the bottom
    strip's drop-down has picked: ``getModels`` brings that machine's
    own model list and default model, and ``selectModel`` has that
    machine's daemon count the pick (the pick itself is the tab's, kept
    in this daemon's tab registry: ``_cmd_select_model``); no daemon's
    default changes.  The command is sent minus ``machine`` and this
    daemon's ``connId``; a ``getModels`` on the ``models`` link lane,
    its reply waited for :data:`_MODELS_REPLY_SECONDS` longer than a
    request's usual budget.

    Returns:
        The machine's ``models`` reply for ``getModels``, ``None`` for
        ``selectModel`` (it has no reply), or an empty ``models`` reply
        carrying the ``error`` when the machine is not registered or
        unreachable; a reply is stamped ``machine`` and ``forwarded``
        and echoes the command's ``generation`` (0 when it had none).
    """
    reply_type = "models" if cmd["type"] == "getModels" else ""
    # A listing may outlast a request's usual budget
    # (_MODELS_REPLY_SECONDS): given up on then, a machine that was
    # only slow to list was reported as not answering and backed off
    # for every request.  On a lane of its own, so the settings sheet
    # and a submit to the machine do not queue behind the listing.
    timeout, lane = machines.REQUEST_TIMEOUT, ""
    if reply_type:
        timeout, lane = timeout + _MODELS_REPLY_SECONDS, "models"
    reply = _machine_reply(
        name, cmd, reply_type, {"models": [], "selected": ""},
        errors=True, timeout=timeout, lane=lane, forwarded=True,
    )
    if not reply_type and "error" not in reply:
        return None
    reply["type"] = "models"
    # The link stamped the command with a generation of its own, which
    # the machine echoed: the page is answered with the one it sent.
    reply["generation"] = cmd.get("generation", 0)
    return reply


MACHINE_FORWARDERS: dict[str, Callable[[str, dict[str, Any]], dict[str, Any] | None]] = {
    **dict.fromkeys(MACHINE_WORKSPACE_REPLIES, machine_workspace_reply),
    **dict.fromkeys(MACHINE_SETTINGS_REPLIES, machine_settings_reply),
    **dict.fromkeys(MACHINE_PANEL_REPLIES, machine_panel_reply),
    "getTaskUpdate": machine_task_update_reply,
    "getTaskTags": machine_task_tags_reply,
    "setTaskTags": machine_task_tags_reply,
    "setTaskBudget": machine_task_budget_reply,
    "getReplayImage": machine_replay_image_reply,
    "getBrandLogos": machine_brand_logos_reply,
    "getMachineLoad": machine_load_reply,
    "getTaskEvents": machine_task_events_reply,
    "getTaskTimeline": machine_task_timeline_reply,
    "shareChatTasks": machine_share_tasks_reply,
    "getFiles": machine_files_reply,
    "recordFileUsage": machine_file_usage,
    "recommendationClicked": machine_recommendation_clicked,
    "recommendationSeen": machine_recommendation_seen,
    "getModels": machine_models_reply,
    "selectModel": machine_models_reply,
    **dict.fromkeys(MACHINE_HISTORY_WRITES, machine_history_write),
    "getProjects": machine_projects_reply,
    **dict.fromkeys(MACHINE_PROJECT_WRITES, machine_project_write),
}
"""Every command a registered machine answers when it carries ``machine``, by its forwarder.

A forwarder returning ``None`` (``recordFileUsage``,
``recommendationClicked``, ``recommendationSeen``, a delivered
``selectModel``) sends no reply."""

MACHINE_READ_QUEUES: dict[str, str] = {
    **dict.fromkeys(
        ("listDir", "gitStatus", "gitLog", "gitShow", "openFile", "checkPaths"), "workspace",
    ),
    "getReplayImage": "images",
    "getBrandLogos": "brand",
    "getTaskEvents": "events",
    "getTaskTimeline": "timeline",
    "getTaskTags": "tags",
    "getProjects": "projects",
}
"""The reads a registered machine answers in the background, by the queue each waits in.

A page that opens a machine's chat sends dozens of them (a
``checkPaths`` per batch of file links, the Source Control view's
status and log), each a round trip to the machine.  They change
nothing there, so none of the sender's later commands waits for them;
those sharing a queue are answered in the order asked, per connection
and machine: the Explorer and the Source Control view as before, while
a folded panel's events, a picture, the welcome screen's logos, the
Task Info line's tags, compact mode's timeline and the machine's
projects wait for none of the others."""

MACHINE_COMMIT_TIMEOUT = 900.0
"""Seconds a machine gets to stage, write a commit message with an LLM and commit.

Beyond what one ``git`` call may take there (300 s), the LLM call and
a wait for the repository's lock: a timeout reports a failure here
while the machine may still commit, so it must not come first.  A
forwarded Git or file action (:func:`machine_workspace_reply`), which
may wait for that lock or copy a whole folder, gets as long.
"""


def machine_autocommit(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Run the Git Commit button's ``autocommitAction`` *cmd* on registered machine *name*.

    The machine's daemon commits the folder *cmd* names (its own
    configured folder when ``workDir`` is empty) and answers the link
    with the tab's ``autocommit_done`` (a link peer gets its own copy
    of the event its browsers get by broadcast; see
    ``ServerApi.autocommit_action``).  The exchange has its own
    ``commit`` lane so the minutes an LLM commit message may take do
    not hold up the machine's file browsing.

    Returns:
        The machine's ``autocommit_done``, or one with ``success``
        false and the ``error`` when the machine is not registered,
        unreachable or silent; either stamped ``machine``.
    """
    return _machine_press(name, cmd, "autocommit_done", {"committed": False})


def machine_create_pr(name: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Run the Create PR button's ``createPrAction`` *cmd* on registered machine *name*.

    The machine's daemon pushes the branch of the folder *cmd* names
    (its own configured folder when ``workDir`` is empty), opens the
    pull request and answers the link with the tab's ``pr_done``, on
    the ``commit`` lane like :func:`machine_autocommit`: a pull request
    asked while the machine still commits for this daemon waits for
    that commit.

    Returns:
        The machine's ``pr_done``, or one with ``success`` false and
        the ``error`` when the machine is not registered, unreachable
        or silent; either stamped ``machine``.
    """
    return _machine_press(name, cmd, "pr_done", {"created": False, "url": ""})


def _machine_press(
    name: str, cmd: dict[str, Any], reply_type: str, nothing_done: dict[str, Any],
) -> dict[str, Any]:
    """Forward the button press *cmd* to machine *name* and return its *reply_type* outcome.

    Args:
        name: The registered machine's name.
        cmd: The ``autocommitAction`` or ``createPrAction`` command.
        reply_type: The outcome event the machine answers the link with.
        nothing_done: The outcome's own fields when the machine did nothing.

    Returns:
        The machine's outcome, or a failed one built from
        *nothing_done* with the ``error``; either stamped ``machine``.
    """
    refused = {"tabId": cmd.get("tabId"), "success": False, **nothing_done}
    return _machine_reply(
        name, cmd, reply_type, refused, timeout=MACHINE_COMMIT_TIMEOUT, lane="commit",
    )


_registered: tuple[object, dict[str, machines.Machine]] = (None, {})
"""The revision of ``machines.json`` (its path and its
:func:`~kiss.agents.sorcar.sea_settings.file_stamp`) and the machines
that :func:`_registered_machine` found in it, by name."""


def _registered_machine(name: str) -> machines.Machine | None:
    """Return the registered machine called *name*, read once per revision of the registry.

    :func:`~kiss.agents.sorcar.machines.find_machine` reads and parses
    ``machines.json``, and every forwarded command (a subpanel's poll,
    a model listing) asked it for the same machine again.  The machine
    found under its name is kept while the file is the one that was
    stamped before it was read and after (as
    ``RemoteAccessServer._machine_keys`` keeps the keys), so a command
    costs one ``stat`` and the first command after a change of the
    registry reads it again.  A machine found by its host, and none,
    are looked up each time: one entry is kept per registered machine
    at most.
    """
    global _registered
    path = machines.machines_file()
    stamp = file_stamp(path)
    seen, found = _registered
    if stamp is None or seen != (path, stamp):
        found = {}
    machine = found.get(name)
    if machine is None:
        machine = machines.find_machine(name)
        if (
            machine is not None and machine.name == name
            and stamp is not None and file_stamp(path) == stamp
        ):
            _registered = ((path, stamp), {**found, name: machine})
    return machine


def _machine_reply(
    name: str, cmd: dict[str, Any], reply_type: str, refused: dict[str, Any],
    *,
    errors: bool = False,
    timeout: float = machines.REQUEST_TIMEOUT,
    lane: str = "",
    forwarded: bool = False,
    taken: bool = False,
    identify: bool = False,
    also: str = "",
) -> dict[str, Any]:
    """Forward *cmd* to registered machine *name* and return its *reply_type* reply.

    The command goes to the machine's daemon minus ``machine`` and this
    daemon's ``connId`` over the machine's *lane* link
    (:func:`~kiss.agents.sorcar.machines.link_for`); *errors*,
    *timeout*, *taken* and *also* are passed to
    :meth:`~kiss.agents.sorcar.machines.MachineLink.request`.  The
    link's socket is closed with a ``saveConfig`` reply: the machine
    lists its models
    next, on the connection the save came in on
    (``_cmd_save_config``), and reads that connection's next frame
    only when the listing has ended.  The command names whose it is
    (``user``), for the machine to carry out only those of its owner
    and of the people it lets sign in: a client's is stamped where it
    is dispatched, and one this daemon makes for a panel of its owner
    (a ``getConfig``, a ``getAppsStatus``) is this machine's owner's.

    Returns:
        The machine's reply, or *refused* completed with the
        ``type`` and the ``error`` when the machine is not registered
        or unreachable; either stamped ``machine`` (and ``forwarded``
        when *forwarded*, for the panels that show where it came from).
        With *identify*, the reply of a registered machine is stamped
        the ``fingerprint`` and ``address`` of the machine it was asked
        of, for a page to tell it from one of another machine that took
        the name meanwhile.
    """
    payload = {k: v for k, v in cmd.items() if k not in ("machine", "connId")}
    if "user" not in payload:
        payload["user"] = users.owner_now()
    machine = _registered_machine(name)
    try:
        if machine is None:
            raise machines.MachineError(f"no machine named {name!r}")
        # Closed after a save: the link's next request (the Machines
        # panel's ping, the sheet's next ``getConfig``) opens a
        # connection of its own.  Sent on the save's, it waited behind
        # the machine's listing of its models, which a freshly started
        # daemon or a slow SEA makes longer than a request is waited
        # for: the machine was reported as not answering and backed off.
        reply = machines.link_for(machine, lane).request(
            payload, reply_type, timeout, errors=errors,
            close_after=cmd["type"] == "saveConfig", taken=taken, also=also,
        )
        # The link stamped the command with a generation of its own,
        # which the machine echoes on some replies (``myModelsData``,
        # ``machines``): the link's, not the page's (``getModels``'s
        # forwarder puts the page's back).
        reply.pop("generation", None)
    except machines.MachineError as exc:
        reply = {**refused, "type": reply_type, "error": str(exc)}
    reply["machine"] = name
    if identify and machine is not None:
        reply["fingerprint"] = machine.fingerprint()
        reply["address"] = machine.address()
    if forwarded:
        reply["forwarded"] = True
    return reply


def recommendations_report() -> dict[str, Any]:
    """Return the RECOMMENDATIONS subpanel's content.

    The suggested tasks the last ``/recommendations`` run stored and,
    ahead of them, the ones added since
    (:func:`kiss.agents.seas.recommendations.recommendations_sea.add_recommendations`),
    without those the user ran, which this call deletes from the
    stored list
    (:func:`kiss.agents.seas.recommendations.recommendations_sea.open_recommendations`).

    Returns:
        ``{"generatedAt": int, "tasks": list[str]}``: when the run
        stored them (epoch milliseconds, ``0`` when nothing is stored
        yet) and the task sentences that are still open.
    """
    stored = open_recommendations()
    return {"generatedAt": _epoch_ms(stored["generatedAt"]), "tasks": stored["tasks"]}


def recommendation_clicked(cmd: dict[str, Any]) -> None:
    """Record the click on a suggestion that a ``recommendationClicked`` command reports.

    The page sends the command when the user opens a row of the
    RECOMMENDATIONS subpanel: ``task`` is the sentence, ``position``
    its place in the list on show (from 1) and ``shown`` that list's
    length (no more than the stored list holds).  The click joins the
    record the next ``/recommendations`` run learns from
    (:func:`kiss.agents.seas.recommendations.feedback.record_click`,
    which takes no sentence but one that was stored), with the time of
    this call's start: the record may be waited for, and a task the
    user sends meanwhile is what became of the click.  A command whose
    fields are of another type or out of range records nothing.

    Args:
        cmd: The command.
    """
    clicked_at = time.time()
    task, position, shown = cmd.get("task"), cmd.get("position"), cmd.get("shown")
    if (
        isinstance(task, str)
        and type(position) is int
        and type(shown) is int
        and 1 <= position <= shown <= MAX_RECOMMENDATIONS
    ):
        record_click(task, position, shown, load_recommendations()["tasks"], clicked_at)


def recommendation_seen(cmd: dict[str, Any]) -> None:
    """Delete the suggestion that a ``recommendationSeen`` command names from the stored list.

    The page sends the command for a row the RECOMMENDATIONS
    subpanel's card has shown for a whole turn, once the turn of the
    row after it has ended too: ``task`` is the sentence.  The
    suggestion leaves the list every reader is shown
    (:func:`kiss.agents.seas.recommendations.recommendations_sea.drop_recommendation`).
    A command whose ``task`` is no string deletes nothing, and so does
    a store that cannot be written: the next reply lists the row again.

    Args:
        cmd: The command.
    """
    task = cmd.get("task")
    if isinstance(task, str):
        with contextlib.suppress(OSError):
            drop_recommendation(task)
