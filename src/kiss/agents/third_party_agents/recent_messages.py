# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Read the recent messages of every signed-in channel, leaving them as they are.

The ``/recommendations`` agent suggests tasks from what reached the user
lately: e-mail, chat messages, notifications.  A channel backend that
can list them without changing them defines::

    def recent_messages(self, since: float, limit: int) -> list[dict[str, Any]]:

It returns the account's messages newer than *since* (epoch seconds),
at most *limit* of them, the newest first, each as::

    {"time": 1796700000.0, "sender": "Ann Lee", "where": "#dev",
     "text": "Can you review the parser fix?", "mine": False}

``where`` names the conversation, mailbox or repository, and ``mine``
says the user wrote the message (an answer already given).  The method
changes nothing at the service and none of the channel's message state:
it marks nothing as read, moves no poller cursor or sync token and
sends nothing.  Signing in is as with any use of the channel: it may
refresh or migrate the stored credential, and Muse-auth logs each
request.  The method raises when the service cannot be read.  It is not
an agent tool (``_NON_TOOL_METHODS``).  Channels whose only read
consumes what it returns (a bot's update queue) define none.

A channel the user can sign in to with several accounts (Slack
workspaces) has its module define::

    def accounts() -> list[str]:

returning the names of the accounts that hold a credential.  Each is
then read with ``agent_cls(account)``, one after the other, as a
section of its own labelled ``Slack (learningsystems)``; the account
named ``default`` keeps the plain label.  An account that gives the
messages an earlier one gave (one sign-in stored under two names) is
left out.  A module whose ``accounts()`` names none is read with
``agent_cls()``.  A module without ``accounts()`` is read with
``agent_cls()`` once for its default account and once for each of its
named accounts (:mod:`.channel_accounts`), each read bound to its
account.

Building the agents means heavy imports, so the daemon reads through a
short-lived subprocess, as it probes the sign-ins
(:mod:`kiss.agents.third_party_agents.auth_status`)::

    python -m kiss.agents.third_party_agents.recent_messages <since> <limit>

which prints one JSON array, one object per signed-in channel account
that has a reader::

    {"name": "slack", "label": "Slack", "messages": [...], "error": ""}

:func:`read_recent_messages` runs that subprocess and parses its answer.
Unlike the status probe it keeps Muse-auth as configured: the reads are
real requests, made with a vault surrogate and passed by the Sentinel as
``read`` actions.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

from kiss.agents.sorcar.agent_dispatch import available_channels
from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.sorcar.sea_commands import caller_runs_connector
from kiss.agents.third_party_agents.auth_status import (
    _account_names,
    _agent,
    _channel_module,
    _run_module,
    channel_label,
    helper_context,
)
from kiss.core import user_context

logger = logging.getLogger(__name__)

_MODULE = "kiss.agents.third_party_agents.recent_messages"

READ_TIMEOUT_SECONDS = 60.0
"""Deadline of one run for all channels; a channel still reading then is reported as timed out."""

READ_PROCESS_TIMEOUT_SECONDS = 90.0
"""Upper bound for the reader subprocess (it gives up on slow channels by itself)."""

MAX_TEXT_CHARS = 400
MAX_NAME_CHARS = 80
MAX_ERROR_CHARS = 300

_WS_RE = re.compile(r"\s+")


def read_recent_messages(since: float, limit: int) -> list[dict[str, Any]]:
    """Run the reader subprocess and parse its JSON answer.

    Args:
        since: Epoch seconds; only messages newer than it are read.
        limit: Most messages per channel.

    Returns:
        One ``{"name", "label", "messages", "error"}`` dict per signed-in
        channel with a reader (see :func:`channel_messages`); empty when
        the subprocess failed.
    """
    try:
        data = _run_module(
            str(since), str(limit), module=_MODULE, timeout=READ_PROCESS_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        logger.warning("reading the recent messages failed", exc_info=True)
        return []
    return data if isinstance(data, list) else []


def _one_line(value: object, limit: int) -> str:
    """Return *value* as one line of at most *limit* characters."""
    flat = _WS_RE.sub(" ", str(value or "")).strip()
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _clean(message: dict[str, Any], now: float) -> dict[str, Any]:
    """Return *message* (a reader's dict) with every field typed, on one line and clipped.

    A time after *now* (a clock that is ahead) counts as *now*.
    """
    return {
        "time": min(float(message.get("time") or 0.0), now),
        "sender": _one_line(message.get("sender"), MAX_NAME_CHARS),
        "where": _one_line(message.get("where"), MAX_NAME_CHARS),
        "text": _one_line(message.get("text"), MAX_TEXT_CHARS),
        "mine": bool(message.get("mine")),
    }


def _has_reader(module: Any) -> bool:
    """Whether a class that *module* defines has a ``recent_messages`` method."""
    return any(
        inspect.isclass(value)
        and value.__module__ == module.__name__
        and callable(getattr(value, "recent_messages", None))
        for value in vars(module).values()
    )


def channel_messages(
    name: str, since: float, limit: int, sections: list[dict[str, Any]], *, account: str = "",
) -> None:
    """Read the recent messages of one account of channel *name* into *sections*.

    Nothing is added for a channel that has no reader, is not signed in
    or cannot be built.  A signed-in account stands in *sections* from
    the start of its read, as the last entry and with the error
    ``"timed out"``; when the read ends, what it gave takes that place.
    One look at the list therefore tells which accounts are read and
    which one still is (the deadline of :func:`all_channel_messages`
    is such a look).  An account whose messages are those of an earlier
    entry is the same sign-in under another name: its section would
    list every message twice, so its entry is taken out again.

    Args:
        name: The channel name, e.g. ``"slack"``.
        since: Epoch seconds; older messages are dropped, whatever the
            channel's reader returned (a service that searches by day
            returns a little more).
        limit: Most messages to keep.
        sections: The accounts of the channel read so far, which only
            this call changes while it runs.  The account's entry is
            ``{"name", "label", "messages", "error"}`` with the label
            ``"<label> (<account>)"`` for an account other than
            ``"default"``, and with the messages newest first (each as
            :func:`_clean` returns it, none dated after now, without
            the empty ones), or with ``error`` saying why the service
            could not be read.
        account: The account to read: a name of the module's
            ``accounts()`` or a named account
            (:mod:`.channel_accounts`), which the read is bound to;
            ``""`` reads the agent the class builds with no argument.
    """
    with use_workspace(account):
        try:
            module, agent_cls = _channel_module(name)
            if not _has_reader(module):
                return
            agent = _agent(agent_cls, account) if account else agent_cls()
            if not agent._is_authenticated():
                return
        except Exception:  # noqa: BLE001 - a channel that cannot be built is not connected
            logger.debug("channel %s cannot be built", name, exc_info=True)
            return
        label = channel_label(name, agent_cls)
        if account not in ("", "default"):
            label = f"{label} ({account})"
        section = {"name": name, "label": label, "messages": [], "error": "timed out"}
        sections.append(section)
        messages: list[dict[str, Any]] = []
        error = ""
        try:
            found = agent._backend.recent_messages(since, limit)
            now = time.time()
            cleaned = [_clean(message, now) for message in found]
            messages = sorted(
                (message for message in cleaned if message["time"] >= since and message["text"]),
                key=_message_time,
                reverse=True,
            )[:limit]
        except Exception as exc:  # noqa: BLE001 - one unreadable channel must not hide the rest
            error = _one_line(f"{type(exc).__name__}: {exc}", MAX_ERROR_CHARS)
    # Each a single change of the list: whoever looks at it meanwhile sees the entry as
    # it was at the start of the read or as it is now, never something in between.
    if messages and any(messages == earlier["messages"] for earlier in sections[:-1]):
        sections.pop()
    else:
        sections[-1] = {**section, "messages": messages, "error": error}


def _channel_sections(
    name: str, since: float, limit: int, sections: list[dict[str, Any]],
) -> None:
    """Read every signed-in account of channel *name* into *sections*, one after the other.

    The accounts are those the channel module's ``accounts()`` names,
    in its order; a module whose ``accounts()`` names none has the one
    account ``agent_cls()`` builds (which may find a credential kept
    where no account is named, as Slack's token file of the time before
    workspaces).  A module without ``accounts()`` has its default
    account and its named ones
    (:func:`~kiss.agents.third_party_agents.auth_status._account_names`).
    Nothing is added for a channel that cannot be built or has no
    reader.

    Args:
        name: The channel name, e.g. ``"slack"``.
        since: Epoch seconds; only messages newer than it are read.
        limit: Most messages per account.
        sections: As for :func:`channel_messages`, which fills it
            account by account: the accounts read by a deadline are
            known from it.
    """
    try:
        module, _ = _channel_module(name)
        if hasattr(module, "accounts"):
            names = module.accounts() or [""]
        else:
            names = ["", *_account_names(module)[1:]]
    except Exception:  # noqa: BLE001 - a channel that cannot be built is not connected
        logger.debug("channel %s cannot be built", name, exc_info=True)
        return
    for account in names:
        channel_messages(name, since, limit, sections, account=account)


def _message_time(message: dict[str, Any]) -> float:
    """Sort key: when *message* was sent."""
    return float(message["time"])


def all_channel_messages(
    since: float, limit: int, timeout: float = READ_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Read the recent messages of every signed-in channel concurrently.

    Every channel has a worker of its own, so a slow one keeps no other
    from being read; the worker reads the channel's accounts one after
    the other (:func:`_channel_sections`).  For a guest of the machine
    the channels are those a guest may run
    (:func:`~kiss.agents.sorcar.sea_commands.caller_runs_connector`):
    no other is built or asked.

    Args:
        since: Epoch seconds; only messages newer than it are read.
        limit: Most messages per channel account.
        timeout: Seconds to wait for all channels; a channel still
            reading afterwards is reported with the accounts read by
            then and, for a signed-in account still being read, a dict
            with its label and the error ``"timed out"``.

    Returns:
        One dict per signed-in channel account with a reader (see
        :func:`channel_messages`), in channel-name order.
    """
    names = [name for name in available_channels() if caller_runs_connector(name)]
    read: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    pool = ThreadPoolExecutor(max_workers=max(len(names), 1))
    futures = [pool.submit(_channel_sections, name, since, limit, read[name]) for name in names]
    wait(futures, timeout=timeout)
    pool.shutdown(wait=False, cancel_futures=True)
    # One look at each channel's list: an account still being read says so itself.
    return [section for name in names for section in list(read[name])]


def main() -> None:
    """Print every signed-in channel's recent messages as one JSON array and exit.

    The arguments are the oldest time to read from (epoch seconds) and
    the most messages per channel; with a first argument ``--guest`` the
    process reads for a guest, in that guest's context
    (:func:`~kiss.agents.third_party_agents.auth_status.helper_context`).
    Exits through ``os._exit`` so a thread stuck in a hung read cannot
    keep the process alive after the answer is out.
    """
    ctx, args = helper_context(sys.argv[1:])
    with user_context.use(ctx):
        answer = all_channel_messages(float(args[0]), int(args[1]))
    sys.stdout.write(json.dumps(answer) + "\n")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
