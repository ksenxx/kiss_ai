# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The conversations of the signed-in chat apps, read and written for the user's own chat page.

The chat between the users of a machine (the Meetings app) also shows
the user's conversations in the third-party chat apps they signed in to
(through KISS Connect or a connector's own sign-in): Slack, Discord,
Microsoft Teams, Google Chat, Mattermost, Matrix, WhatsApp.  A channel
backend that can do this defines three methods, none of them an agent
tool (``_NON_TOOL_METHODS``)::

    def chat_conversations(self, limit: int) -> list[dict[str, Any]]:
    def chat_messages(self, conversation: str, limit: int) -> list[dict[str, Any]]:
    def chat_send(self, conversation: str, text: str) -> dict[str, Any] | None:

:meth:`chat_conversations` lists at most *limit* of the conversations
the signed-in identity can read and write in, the most recently active
first where the service tells, each as::

    {"id": "C0AKYSNLB7W", "name": "#dev", "kind": "channel",
     "where": "Acme", "time": 1796700000.0}

``id`` is the backend's own opaque key of the conversation (what the
two other methods are given back), ``kind`` is ``"direct"`` (one other
person), ``"group"`` (a few people, no name of its own) or
``"channel"``, ``where`` names the workspace, server or team it is in
(``""`` when the service has no such thing), and ``time`` is when it
was last active (epoch seconds, ``0`` when the service does not say).

:meth:`chat_messages` returns the newest *limit* messages of one
conversation, the oldest first, each as::

    {"id": "1796700000.000100", "time": 1796700000.0, "sender": "Ann Lee",
     "text": "Can you review the parser fix?", "mine": False}

``mine`` says the signed-in identity wrote it.  A message without text
(a join, a file alone) may stand with a short text that says what it
is, or be left out.

:meth:`chat_send` sends *text* to the conversation as the signed-in
identity and returns the message as :meth:`chat_messages` would list
it, or ``None`` when the service does not say what it made.  It makes
exactly one request that writes (the Sentinel's ``write``): the user's
press of Send is the approval of that one request (:func:`send`).

The two reads change nothing at the service and none of the channel's
message state: they mark nothing as read and move no poller cursor.
All three are called on the backend of an agent that is signed in
(``_is_authenticated()``) and was not connected: a backend that needs
:meth:`connect` first calls it itself.  They raise when the service
cannot be read or written; the text of the error is shown to the user.

The accounts are those of :mod:`kiss.agents.third_party_agents.recent_messages`:
a module's ``accounts()`` when it has one, else its default account and
its named accounts (:mod:`.channel_accounts`).

Building the agents means heavy imports, so the daemon runs this module
as a short-lived subprocess (:func:`run`), as it probes the sign-ins::

    python -m kiss.agents.third_party_agents.chat_apps overview <limit>
    python -m kiss.agents.third_party_agents.chat_apps messages <app> <account> <id> <limit>
    python -m kiss.agents.third_party_agents.chat_apps send <app> <account> <id>

The text to send is in the environment (:data:`TEXT_VARIABLE`), not on
the command line, which other programs of the machine can read.  Each
prints one JSON object (:func:`overview`, :func:`messages`, :func:`send`).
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
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from typing import Any

from kiss.agents.sorcar.agent_dispatch import available_channels
from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.sorcar.sea_commands import caller_runs_connector
from kiss.agents.third_party_agents import channel_accounts
from kiss.agents.third_party_agents.auth_status import (
    _account_names,
    _account_service,
    _agent,
    _channel_module,
    _run_module,
    channel_label,
    helper_context,
)
from kiss.core import user_context

logger = logging.getLogger(__name__)

_MODULE = "kiss.agents.third_party_agents.chat_apps"

TEXT_VARIABLE = "KISS_CHAT_APPS_TEXT"
"""The environment variable that holds the text a ``send`` subprocess sends."""

OVERVIEW_SECONDS = 40.0
"""Deadline of the overview of all apps; an account still being read then says so."""
PROCESS_SECONDS = 60.0
"""Upper bound for one subprocess (the overview gives up on slow accounts by itself)."""

MAX_TEXT_CHARS = 4000
MAX_NAME_CHARS = 120
MAX_ERROR_CHARS = 300
MAX_ID_CHARS = 400
MOST_CONVERSATIONS = 200
MOST_MESSAGES = 100

TIMED_OUT = "The app did not answer in time."
NOT_SIGNED_IN = "That account is not signed in on this machine."
UNKNOWN_APP = "That chat app cannot be read here."
EMPTY_TEXT = "There is nothing to send."

_WS_RE = re.compile(r"\s+")
_METHODS = ("chat_conversations", "chat_messages", "chat_send")


def run(*args: str, text: str = "") -> dict[str, Any]:
    """Run this module as a subprocess for whoever is current and return what it printed.

    Args:
        *args: The operation and its arguments (module docstring).
        text: The text a ``send`` sends; given in the environment.

    Returns:
        The subprocess's JSON object; ``{"error": "..."}`` when it did
        not finish or printed none.
    """
    try:
        answer = _run_module(
            *args, module=_MODULE, timeout=PROCESS_SECONDS, extra_env={TEXT_VARIABLE: text},
        )
    except subprocess.TimeoutExpired:
        return {"error": TIMED_OUT}
    except (OSError, ValueError, IndexError):
        logger.warning("the chat apps helper failed", exc_info=True)
        return {"error": "The chat apps could not be read."}
    return dict(answer)


def _one_line(value: object, limit: int) -> str:
    """Return *value* as one line of at most *limit* characters."""
    flat = _WS_RE.sub(" ", str(value or "")).strip()
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _error(exc: BaseException) -> str:
    """Return what the user is told of *exc*: its own words when it has some, on one line."""
    said = str(exc) or type(exc).__name__
    return _one_line(said, MAX_ERROR_CHARS)


def _conversation(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Return *entry* (a backend's conversation) with every field typed; ``None`` without an id."""
    ident = str(entry.get("id") or "")
    if not ident or len(ident) > MAX_ID_CHARS:
        return None
    return {
        "id": ident,
        "name": _one_line(entry.get("name") or ident, MAX_NAME_CHARS),
        "kind": entry["kind"],
        "where": _one_line(entry.get("where"), MAX_NAME_CHARS),
        "time": float(entry.get("time") or 0.0),
    }


def _message(entry: dict[str, Any], now: float) -> dict[str, Any]:
    """Return *entry* (a backend's message) with every field typed and clipped.

    A time after *now* (a clock that is ahead) counts as *now*; the text
    keeps its lines.
    """
    text = str(entry.get("text") or "").strip()
    if len(text) > MAX_TEXT_CHARS:
        text = text[: MAX_TEXT_CHARS - 1].rstrip() + "…"
    return {
        "id": str(entry.get("id") or "")[:MAX_ID_CHARS],
        "time": min(float(entry.get("time") or 0.0), now),
        "sender": _one_line(entry.get("sender"), MAX_NAME_CHARS),
        "text": text,
        "mine": bool(entry.get("mine")),
    }


def _has_chat(module: Any) -> bool:
    """Whether a class that *module* defines has the three chat methods (module docstring)."""
    return any(
        inspect.isclass(value)
        and value.__module__ == module.__name__
        and all(callable(getattr(value, method, None)) for method in _METHODS)
        for value in vars(module).values()
    )


def _accounts(module: Any) -> list[str]:
    """Return the accounts of *module*'s channel, as :mod:`.recent_messages` reads them.

    ``""`` stands for the account the agent class builds with no argument.
    """
    if hasattr(module, "accounts"):
        return list(module.accounts()) or [""]
    return ["", *_account_names(module)[1:]]


def _apps() -> list[str]:
    """Return the channels whose chats the caller may read: those a guest may run, for a guest."""
    return [name for name in available_channels() if caller_runs_connector(name)]


def _signed_in(name: str, account: str) -> tuple[Any, Any] | None:
    """Return the module of channel *name* and the agent of *account*, signed in, else ``None``.

    The caller is bound to *account* (``use_workspace``) and has seen
    that the channel has the chat methods (:func:`_has_chat`).
    """
    module, agent_cls = _channel_module(name)
    agent = _agent(agent_cls, account) if account else agent_cls()
    return (module, agent) if agent._is_authenticated() else None


def _label(name: str, account: str) -> str:
    """Return how the account *account* of channel *name* is shown: ``Slack (acme)``."""
    _, agent_cls = _channel_module(name)
    label = channel_label(name, agent_cls)
    return label if account in ("", channel_accounts.DEFAULT) else f"{label} ({account})"


def _account_overview(
    name: str, account: str, limit: int, entries: list[dict[str, Any]],
) -> None:
    """List the conversations of one account of channel *name* into *entries*.

    Nothing is added for an account that is not signed in or a channel
    without the chat methods.  A signed-in account stands in *entries*
    from the start of its read, as the last entry, with the error
    :data:`TIMED_OUT`; when the read ends, what it gave takes that
    place, so the deadline of :func:`overview` sees which accounts are
    still read.  An account whose conversations are those of an earlier
    entry is one sign-in under two names: its entry is taken out again.
    """
    with use_workspace(account):
        try:
            found = _signed_in(name, account)
        except Exception:  # noqa: BLE001 - a channel that cannot be built is not connected
            logger.debug("channel %s cannot be built", name, exc_info=True)
            return
        if found is None:
            return
        _, agent = found
        entry = {
            "app": name, "account": account, "label": _label(name, account),
            "conversations": [], "error": TIMED_OUT,
        }
        entries.append(entry)
        conversations: list[dict[str, Any]] = []
        error = ""
        try:
            listed = (_conversation(c) for c in agent._backend.chat_conversations(limit))
            conversations = [c for c in listed if c is not None][:limit]
        except Exception as exc:  # noqa: BLE001 - one unreadable account must not hide the rest
            error = _error(exc)
    if conversations and any(conversations == e["conversations"] for e in entries[:-1]):
        entries.pop()
    else:
        entries[-1] = {**entry, "conversations": conversations, "error": error}


def _app_overview(name: str, limit: int, entries: list[dict[str, Any]]) -> None:
    """List the conversations of every signed-in account of channel *name*, one after the other."""
    try:
        module, _ = _channel_module(name)
        if not _has_chat(module):
            return
        accounts = _accounts(module)
    except Exception:  # noqa: BLE001 - a channel that cannot be built is not connected
        logger.debug("channel %s cannot be built", name, exc_info=True)
        return
    for account in accounts:
        _account_overview(name, account, limit, entries)


def overview(limit: int, timeout: float = OVERVIEW_SECONDS) -> dict[str, Any]:
    """Return the conversations of every signed-in account of every chat app.

    Every app has a worker of its own, so a slow one keeps no other
    from being read.

    Args:
        limit: Most conversations per account (at most
            :data:`MOST_CONVERSATIONS`).
        timeout: Seconds to wait for all apps; an account still being
            read then has the error :data:`TIMED_OUT`.

    Returns:
        ``{"apps": [...]}``: one ``{"app", "account", "label",
        "conversations", "error"}`` per signed-in account, in app-name
        order.
    """
    limit = max(1, min(limit, MOST_CONVERSATIONS))
    names = _apps()
    read: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    pool = ThreadPoolExecutor(max_workers=max(len(names), 1))
    futures = [pool.submit(_app_overview, name, limit, read[name]) for name in names]
    wait(futures, timeout=timeout)
    pool.shutdown(wait=False, cancel_futures=True)
    return {"apps": [entry for name in names for entry in list(read[name])]}


def _bound(name: str, account: str) -> tuple[Any, Any]:
    """Return the module and the signed-in agent of *account* of chat app *name*.

    The caller is bound to *account* (``use_workspace``).

    Raises:
        ValueError: The caller may not read the app, it has no chat
            methods, or the account is not one of its signed-in ones;
            the text is for the user.
    """
    if name not in _apps():
        raise ValueError(UNKNOWN_APP)
    module, _ = _channel_module(name)
    if not _has_chat(module):
        raise ValueError(UNKNOWN_APP)
    if account not in _accounts(module):
        raise ValueError(NOT_SIGNED_IN)
    found = _signed_in(name, account)
    if found is None:
        raise ValueError(NOT_SIGNED_IN)
    return found


def messages(name: str, account: str, conversation: str, limit: int) -> dict[str, Any]:
    """Return the newest messages of one conversation of a chat app.

    Args:
        name: The app (channel name), e.g. ``"slack"``.
        account: The account, as :func:`overview` names it.
        conversation: The conversation's ``id``, as :func:`overview` gave it.
        limit: Most messages (at most :data:`MOST_MESSAGES`).

    Returns:
        ``{"messages": [...], "error": ""}`` with the messages the oldest
        first, or ``{"messages": [], "error": "..."}``.
    """
    limit = max(1, min(limit, MOST_MESSAGES))
    try:
        with use_workspace(account):
            _, agent = _bound(name, account)
            found = agent._backend.chat_messages(conversation, limit)
        now = time.time()
        listed = [_message(m, now) for m in found]
        return {"messages": sorted(listed, key=_message_time)[-limit:], "error": ""}
    except Exception as exc:  # noqa: BLE001 - the user is told what went wrong
        return {"messages": [], "error": _error(exc)}


def _message_time(message: dict[str, Any]) -> float:
    """Sort key: when *message* was sent."""
    return float(message["time"])


@contextmanager
def _approved(module: Any, account: str) -> Iterator[None]:
    """Approve one write of *account* of *module*'s channel at the Muse-auth Sentinel.

    The user pressed Send for the text: that is the approval of the one
    write :meth:`chat_send` makes, which the Sentinel would ask for
    otherwise.  The grant is pinned to the writes of this block: no
    other request of the app uses it (another send, an agent's write),
    and the writes of this block use no other grant of the user's (its
    reads are decided as any read).  It is withdrawn
    when the block ends and expires with this process's deadline, so
    one that the send did not use approves nothing later.  Nothing
    when Muse-auth is off.
    """
    from kiss.agents.third_party_agents.muse_auth._common import (
        muse_auth_enabled,
        policy_service,
    )

    if not muse_auth_enabled():
        yield
        return
    from kiss.agents.third_party_agents.muse_auth.client import approving, grant, revoke

    service = policy_service(_account_service(module, account or channel_accounts.DEFAULT))
    grant_id = grant(service, "write", "once", ttl=PROCESS_SECONDS, pinned=True)
    try:
        with approving(grant_id, "write"):
            yield
    finally:
        revoke(service, "write", grant_id)


def send(name: str, account: str, conversation: str, text: str) -> dict[str, Any]:
    """Send *text* to one conversation of a chat app as the signed-in account.

    Args:
        name: The app (channel name), e.g. ``"slack"``.
        account: The account, as :func:`overview` names it.
        conversation: The conversation's ``id``, as :func:`overview` gave it.
        text: What to send: at most :data:`MAX_TEXT_CHARS` characters,
            not only white space.

    Returns:
        ``{"message": {...} or None, "error": ""}``, or
        ``{"message": None, "error": "..."}`` when nothing was sent.
    """
    if not text.strip():
        return {"message": None, "error": EMPTY_TEXT}
    if len(text) > MAX_TEXT_CHARS:
        return {"message": None, "error": f"A message has {MAX_TEXT_CHARS:,} characters at most."}
    try:
        with use_workspace(account):
            module, agent = _bound(name, account)
            with _approved(module, account):
                sent = agent._backend.chat_send(conversation, text)
    except Exception as exc:  # noqa: BLE001 - the user is told what went wrong
        return {"message": None, "error": _error(exc)}
    return {"message": _message(sent, time.time()) if sent else None, "error": ""}


def _answer(args: list[str]) -> dict[str, Any]:
    """Carry out the operation that *args* name (module docstring) and return its JSON object."""
    op = args[0] if args else ""
    if op == "overview" and len(args) == 2:
        return overview(int(args[1]))
    if op == "messages" and len(args) == 5:
        return messages(args[1], args[2], args[3], int(args[4]))
    if op == "send" and len(args) == 4:
        return send(args[1], args[2], args[3], os.environ.get(TEXT_VARIABLE, ""))
    return {"error": f"unknown operation: {' '.join(args)[:80]}"}


def main() -> None:
    """Print the answer of one operation (module docstring) as one JSON object and exit.

    With a first argument ``--guest`` the process works for a guest, in
    that guest's context
    (:func:`~kiss.agents.third_party_agents.auth_status.helper_context`).
    Exits through ``os._exit`` so a thread stuck in a hung read cannot
    keep the process alive after the answer is out.
    """
    ctx, args = helper_context(sys.argv[1:])
    with user_context.use(ctx):
        answer = _answer(args)
    sys.stdout.write(json.dumps(answer) + "\n")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
