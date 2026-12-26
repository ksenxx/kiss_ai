# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Report the authentication status of every third-party channel agent.

The right sidebar's "Connectors" panel lists each installed channel agent
with a connected / not-connected badge.  Deciding that means importing
the channel module, building its agent (which loads the credentials
persisted under ``$KISS_HOME/third_party_agents/``) and asking
``_is_authenticated()`` -- heavy imports and client construction that
must not run inside the long-lived kiss-web daemon.  The daemon
therefore runs this module as a short-lived subprocess::

    python -m kiss.agents.third_party_agents.auth_status

which prints one JSON array on stdout, one object per channel::

    {"name": "slack", "label": "Slack", "authenticated": true, "error": "",
     "gateway": true, "accounts": ["default", "learningsystems"]}

``accounts`` names the accounts of the channel that are signed in
(:mod:`.channel_accounts`; a channel is connected when one is).
:func:`probe_statuses` runs that subprocess and parses its answer; it
serves the sidebar's Connectors panel and the ``/recommendations`` agent.
The panel's Disconnect button runs the module the same way with
``--disconnect <channel> [<account>]`` (:func:`disconnect`), which
forgets the sign-in of that account of the channel (``default`` when
none is named) on this machine.

Channels are probed concurrently, each with a deadline: a channel whose
constructor hangs (a network call, a stuck bridge) is reported with
``authenticated: null`` instead of delaying every other row.

A status check changes as little as it can.  In Muse-auth mode (the
default, see :mod:`kiss.agents.third_party_agents.muse_auth`) building
an agent mints a vault surrogate -- an entry the auth daemon keeps --
and migrates legacy plaintext credentials into the vault.  So the probe
asks the vault once which services are enrolled, then builds the agents
with Muse-auth switched off (``KISS_MUSE_AUTH=0``, which reads the
legacy credential files); a channel counts as connected when either
source has its credential.  Building an agent can still write a
refreshed token: a legacy Discord user sign-in whose access token is
about to expire is refreshed as the agent is built, and the new token
is saved to its ``config.json``.

The subprocess works for whoever the caller works for
(:mod:`kiss.core.user_context`): it is started as a trusted helper of
the daemon (:func:`kiss.core.guest.helper`) with ``KISS_HOME`` naming
the caller's store, so a guest's panel shows and forgets the guest's own
sign-ins.  For a guest it runs with Muse-auth off (the credential daemon
is the owner's, and none is started for a guest) and with ``--guest``:
whatever a connector's status check or clear tool connects to, it is a
public address (:func:`kiss.core.guard_proxy.guard_process`), and a
connector is built and asked in the guest's context, as in the daemon:
a guest's Disconnect deletes nothing of a connector that is the owner's
on this machine (WhatsApp).  The probe builds and lists for a guest the
connectors a guest may run, and no other
(:func:`kiss.agents.sorcar.sea_commands.caller_runs_connector`): the
owner's are not in a guest's panel.  The guest's e-mail address and
home reach the subprocess in its environment (:data:`_GUEST_USER`,
:data:`_GUEST_HOME`), not on its command line, which every program of
the machine can read.
"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.agent_dispatch import available_channels
from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.sorcar.sea_commands import caller_runs_connector
from kiss.agents.third_party_agents import _google_oauth, channel_accounts
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    NotDone,
    config_lock_path,
    delete_named_account,
)
from kiss.core import guard_proxy, guest, singularity, user_context
from kiss.core.config import kiss_home
from kiss.core.processes import run_process_group
from kiss.core.user_context import UserContext

logger = logging.getLogger(__name__)

# Environment variables of a ``--guest`` subprocess: the e-mail address
# of the guest it works for, and the home of that guest's programs.
_GUEST_USER = "KISS_GUEST_USER"
_GUEST_HOME = "KISS_GUEST_HOME"

# The servers this installation names for the connectors in place of the
# services' own (a test names local ones).  A guest's subprocess asks the
# servers the daemon asks: these are told to it beside what every helper
# is told of the daemon's environment (:func:`kiss.core.guest.helper_env`).
_ENDPOINTS = (
    "DISCORD_API_BASE", "DISCORD_OAUTH_BASE", "GITHUB_OAUTH_BASE", "GOOGLE_API_BASE",
    "GOOGLE_OAUTH_BASE", "KISS_SLACK_BASE_URL", "LINE_API_BASE", "MSTEAMS_LOGIN_BASE",
    "TWITCH_OAUTH_BASE", "ZALO_API_BASE",
)

# Per-run deadline for the whole probe; channels still running when it
# expires are reported as unknown.
PROBE_TIMEOUT_SECONDS = 20.0

# Upper bound for the probe subprocess (the probe gives up on slow
# channels after PROBE_TIMEOUT_SECONDS by itself).
PROBE_PROCESS_TIMEOUT_SECONDS = 45.0

_MODULE = "kiss.agents.third_party_agents.auth_status"


def _run_module(
    *args: str, module: str = _MODULE, timeout: float = PROBE_PROCESS_TIMEOUT_SECONDS,
    ended: Callable[[], None] | None = None, extra_env: dict[str, str] | None = None,
) -> Any:
    """Run a connector helper module as a subprocess and return the JSON of its last output line.

    The subprocess is a helper of the daemon working on the store of
    whoever is current (module docstring).  Its environment is a
    helper's (:func:`kiss.core.guest.helper_env`) with the servers the
    daemon's environment names for the connectors (:data:`_ENDPOINTS`).
    Python is started with ``-P``: it then takes no code from the folder
    the daemon runs in, which may be one a guest's programs write to (a
    work folder shared with the guest).  The subprocess ends with the
    call (:func:`kiss.core.processes.run_process_group`): a task that
    is stopped while it starts or waits for its helper leaves none at
    work on a store that is sealed after the task.

    Args:
        *args: The command-line arguments (none: the status probe).
        module: The module to run: this one, or another whose ``main``
            starts with :func:`helper_context`
            (:mod:`kiss.agents.third_party_agents.recent_messages`).
        timeout: Seconds the subprocess may take.
        ended: Called every moment while the subprocess runs and once
            more when it has ended, or ``None``: what it raises ends
            the subprocess and is raised here, in place of an answer.
        extra_env: More variables of the subprocess's environment: what
            it is given that the command line, which other programs of
            the machine can read, is not to show (a text to send,
            :mod:`kiss.agents.third_party_agents.chat_apps`).

    Raises:
        OSError, subprocess.TimeoutExpired, ValueError, IndexError: The
            subprocess did not start, did not finish in *timeout*
            seconds, or printed no JSON.
    """
    env = guest.helper_env()
    env.update({name: os.environ[name] for name in _ENDPOINTS if name in os.environ})
    env.update(extra_env or {})
    for_guest = []
    ctx = user_context.current()
    if ctx is not None:
        for_guest = ["--guest"]
        env[_GUEST_USER], env[_GUEST_HOME] = ctx.user, str(ctx.home)
    with guest.helper():
        proc = run_process_group(
            [sys.executable, "-P", "-m", module, *for_guest, *args], timeout, env, ended,
        )
    if ended is not None:
        ended()  # A subprocess that ended by itself since the last call is not asked about.
    return json.loads(proc.stdout.strip().splitlines()[-1])


def probe_statuses(ended: Callable[[], None] | None = None) -> list[dict[str, Any]]:
    """Run the auth-status probe subprocess and parse its JSON answer.

    Args:
        ended: Called every moment while the probe runs and once more
            when it has ended, or ``None``: what it raises ends the
            probe and is raised here, in place of what it found
            (:func:`kiss.core.guest.store_held` gives one that tells
            the probe of a guest who locks their files to end).

    Returns:
        The probe's status list (see :func:`channel_status`); empty when
        the probe failed.
    """
    try:
        data = _run_module(ended=ended)
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        logger.warning("apps auth-status probe failed", exc_info=True)
        return []
    return data if isinstance(data, list) else []


def disconnect(name: str, account: str = channel_accounts.DEFAULT) -> str:
    """Forget the sign-in of one account of channel *name* on this machine, in a subprocess.

    Building the channel's agent means heavy imports, so the daemon
    runs :func:`disconnect_channel` the way it runs the probe.

    Args:
        name: The channel name, e.g. ``"slack"``.
        account: The account, as the probe's ``accounts`` names it.

    Returns:
        ``""`` when the sign-in is forgotten, else why it is not.
    """
    try:
        answer = _run_module("--disconnect", name, account)
        return str(answer["error"])
    except (OSError, subprocess.TimeoutExpired, ValueError, LookupError, TypeError):
        logger.warning("disconnecting %s (%s) failed", name, account, exc_info=True)
        return "the disconnect did not finish"


def _agent_class(module: Any) -> type[BaseChannelAgent] | None:
    """Return the channel agent class *module* defines, or ``None``.

    The channel-agent contract: each channel module defines exactly
    one :class:`BaseChannelAgent` subclass of its own.  Classes merely
    imported into the module are ignored.

    Args:
        module: An imported ``<channel>.<channel>_sea`` module.
    """
    for value in vars(module).values():
        if (
            inspect.isclass(value)
            and value.__module__ == module.__name__
            and issubclass(value, BaseChannelAgent)
            and value is not BaseChannelAgent
        ):
            return value
    return None


def _channel_module(name: str) -> tuple[Any, type[BaseChannelAgent]]:
    """Import channel *name*'s module and return it with the agent class it defines.

    Args:
        name: The channel name, e.g. ``"slack"``.

    Raises:
        ImportError: The channel has no importable ``<name>_sea`` module.
        RuntimeError: The module defines no channel agent.
    """
    module = importlib.import_module(f"kiss.agents.third_party_agents.{name}.{name}_sea")
    agent_cls = _agent_class(module)
    if agent_cls is None:
        raise RuntimeError("module defines no channel agent")
    return module, agent_cls


_MAX_WORKERS = 8

# Muse vault service names that differ from the channel name and are
# not declared as the module's ``_SERVICE`` (the Google Workspace
# channels declare theirs, e.g. ``gcal`` -> ``google_calendar``).
_MUSE_SERVICES = {"brave": "brave_search"}

# Brand spellings that splitting the class name at case changes gets
# wrong (``GitHubAgent`` -> "Git Hub").
_BRAND_LABELS = {
    "bluebubbles": "BlueBubbles",
    "dingtalk": "DingTalk",
    "github": "GitHub",
    "imessage": "iMessage",
    "line": "LINE",
    "msteams": "Microsoft Teams",
    "ntfy": "ntfy",
    "simplex": "SimpleX Chat",
    "wecom": "WeCom",
    "whatsapp": "WhatsApp",
}


def channel_label(name: str, agent_cls: type | None = None) -> str:
    """Return a human-readable name for a channel.

    Known brand spellings win; otherwise the label is derived from the
    agent class name (``HomeAssistantAgent`` -> ``"Home Assistant"``),
    falling back to the capitalized module name.

    Args:
        name: The channel name (``<name>/<name>_sea.py``).
        agent_cls: The channel's agent class, when it could be loaded.

    Returns:
        The display label.
    """
    if name in _BRAND_LABELS:
        return _BRAND_LABELS[name]
    base = agent_cls.__name__ if agent_cls is not None else ""
    if base.endswith("Agent"):
        base = base[: -len("Agent")]
    if not base:
        return name.capitalize()
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", base)


def vault_services() -> set[str] | None:
    """Return the services enrolled in the Muse-auth vault.

    Returns:
        The enrolled service names, or ``None`` when Muse-auth is off or
        its daemon cannot answer.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
    from kiss.agents.third_party_agents.muse_auth.client import enrolled_services

    if not muse_auth_enabled():
        return None
    try:
        return set(enrolled_services())
    except Exception:  # noqa: BLE001 - no vault answer: fall back to the files
        return None


def _channel_name(module: Any) -> str:
    """Return the channel name of a channel module (``telegram`` for ``...telegram_sea``)."""
    return str(module.__name__).rpartition(".")[2].removesuffix("_sea")


def _root_service(module: Any) -> str:
    """Return the vault service of the default account of *module*'s channel."""
    name = _channel_name(module)
    return getattr(module, "_SERVICE", None) or _MUSE_SERVICES.get(name, name)


def _account_service(module: Any, account: str) -> str:
    """Return the vault service of *account* of *module*'s channel.

    ``<root>-<account>`` (:func:`.channel_accounts.service`), or what a
    module that names its accounts' services itself says (Slack's
    ``_muse_service``).
    """
    own_service = getattr(module, "_muse_service", None)
    if callable(own_service):
        return str(own_service(account))
    return channel_accounts.service(_root_service(module), account)


def account_path(module: Any, *parts: str) -> Path | None:
    """Return the path of a file or folder of the bound account of *module*'s channel.

    Args:
        module: A channel module (``..._sea``).
        *parts: The names from the account's folder down to the file;
            none for the folder itself.

    Returns:
        The path in the folder of the module's ``_config`` file or of a
        Google service's sign-in record (:func:`.channel_accounts.path`
        from the channel's folder), or ``None`` for a module that keeps
        its accounts itself (Slack).

    Raises:
        ValueError: When a link is on the way to the path
            (:func:`.channel_accounts.path`); the text is for the user.
    """
    config = getattr(module, "_config", None)
    if isinstance(config, ChannelConfig):
        return config.account_path(*parts)
    service = getattr(module, "_SERVICE", None)
    if service in _google_oauth.SCOPES:
        return channel_accounts.path(_google_oauth.service_dir(service), *parts)
    return None


def _own_accounts(module: Any) -> list[str] | None:
    """Return the accounts *module* keeps itself (its ``accounts()``), else ``None``.

    Args:
        module: A channel agent module; Slack's names its workspaces.

    Returns:
        The names its ``accounts()`` lists, or ``None`` when it has none.
    """
    own: Callable[[], Iterable[object]] | None = getattr(module, "accounts", None)
    return [str(account) for account in own()] if callable(own) else None


def _account_names(module: Any) -> list[str]:
    """Return the accounts *module*'s channel may be signed in with, ``default`` first.

    A module that keeps its accounts itself names them with its
    ``accounts()`` (Slack's workspaces); every other channel has
    ``default`` and the named accounts that have a folder or a vault
    entry (:func:`.channel_accounts.named`).  Whether an account is
    signed in is :func:`_signed_in`'s question.
    """
    own = _own_accounts(module)
    if own is not None:
        names = sorted(own)
    else:
        with use_workspace(channel_accounts.DEFAULT):
            channel_dir = account_path(module)
        root = _root_service(module)
        names = channel_accounts.named(channel_dir, root) if channel_dir else []
    return [channel_accounts.DEFAULT, *(n for n in names if n != channel_accounts.DEFAULT)]


def _agent(agent_cls: type[BaseChannelAgent], account: str) -> BaseChannelAgent:
    """Build the agent of *account* of a channel; the caller is bound to that account.

    An agent class that takes ``workspace`` (Slack's, whose default is
    its ``default`` workspace) is given the account; every other one
    takes the account it is built in.
    """
    if "workspace" in inspect.signature(agent_cls).parameters:
        return agent_cls(workspace=account)
    return agent_cls()


def _signed_in(
    agent_cls: type[BaseChannelAgent], account: str, enrolled: set[str] | None
) -> bool:
    """Return whether *account* of *agent_cls*'s channel is signed in.

    The agents are built with Muse-auth off (see ``main``), so a sign-in
    the vault holds is recognised here, by the account's vault service
    (:func:`_account_service`).  A Google sign-in is its record file plus
    its vault entry: an entry alone may be the leftover of an older install.
    """
    module = sys.modules[agent_cls.__module__]
    root = _root_service(module)
    with use_workspace(account):
        if root in _google_oauth.SCOPES:
            in_vault = enrolled is not None and _google_oauth.in_vault(root)
        else:
            in_vault = enrolled is not None and _account_service(module, account) in enrolled
        return in_vault or bool(_agent(agent_cls, account)._is_authenticated())


def _config_paths(module: Any) -> list[Path]:
    """Return the paths of the config files of the bound account of *module*'s channel.

    Raises:
        ValueError: When a link is on the way to a config file of the account.
    """
    return [value.path for value in vars(module).values() if isinstance(value, ChannelConfig)]


def _stored(
    agent_cls: type[BaseChannelAgent], account: str, enrolled: set[str] | None
) -> bool:
    """Return whether a sign-in of *account* of *agent_cls*'s channel is stored on this machine.

    A config file of it is on disk (:func:`_config_paths`), or the
    account is signed in (:func:`_signed_in`).
    """
    with use_workspace(account):
        on_disk = any(path.exists() for path in _config_paths(sys.modules[agent_cls.__module__]))
    return on_disk or _signed_in(agent_cls, account, enrolled)


def agent_accounts(
    agent_cls: type[BaseChannelAgent], enrolled: set[str] | None = None
) -> list[str]:
    """Return the accounts of *agent_cls*'s channel that are signed in.

    Args:
        agent_cls: The channel's agent class.
        enrolled: Services enrolled in the Muse-auth vault (see
            :func:`vault_services`); an account whose service is in it
            is connected whatever its credential files say.

    Returns:
        ``default`` first when it is signed in, then the others in name
        order.
    """
    names = _account_names(sys.modules[agent_cls.__module__])
    return [account for account in names if _signed_in(agent_cls, account, enrolled)]


def has_account(
    agent_cls: type[BaseChannelAgent], account: str, enrolled: set[str] | None = None
) -> bool:
    """Return whether anything of *account* of *agent_cls*'s channel is stored on this machine.

    Args:
        agent_cls: The channel's agent class.
        account: The account.
        enrolled: Services enrolled in the Muse-auth vault (see
            :func:`vault_services`).

    Returns:
        ``True`` when the account is signed in or has a config file
        (:func:`_stored`), or is a named account that still has a
        folder or a vault entry.

    Raises:
        ValueError: When *account* is no account name and none of a
            channel that keeps its accounts itself; the text is for the
            user.
    """
    names = _account_names(sys.modules[agent_cls.__module__])
    return account in names[1:] or _stored(agent_cls, account, enrolled)


def connected_accounts(name: str) -> list[str]:
    """Return the accounts of channel *name* that are signed in.

    Reads the vault's enrollments itself (:func:`vault_services`) and
    builds the channel's agent for each account that is not in the
    vault, with Muse-auth as configured.

    Args:
        name: The channel name, e.g. ``"telegram"``.

    Returns:
        ``default`` first when it is signed in, then the others in name
        order, e.g. ``["default", "work"]``.

    Raises:
        ImportError, RuntimeError: The channel has no agent module.
    """
    _, agent_cls = _channel_module(name)
    return agent_accounts(agent_cls, vault_services())


def channel_status(name: str, enrolled: set[str] | None = None) -> dict[str, Any]:
    """Probe one channel agent's authentication state.

    Args:
        name: The channel name, e.g. ``"slack"``.
        enrolled: Services enrolled in the Muse-auth vault (see
            :func:`vault_services`); an account of a channel whose
            service is in it is connected whatever its credential files
            say.

    Returns:
        ``{"name", "label", "authenticated", "error", "gateway",
        "accounts"}`` where ``accounts`` names the accounts that are
        signed in (:func:`agent_accounts`), ``authenticated`` tells
        whether one is (``True``/``False``), or is ``None`` when the
        agent could not be built (``error`` then says why), and
        ``gateway`` tells whether the channel has a gateway (poll) mode:
        a chat of it can take tasks and get their results back.
    """
    agent_cls: type | None = None
    gateway = False
    accounts: list[str] = []
    try:
        module, agent_cls = _channel_module(name)
        gateway = callable(getattr(module, "_make_backend", None))
        accounts = agent_accounts(agent_cls, enrolled)
        authenticated: bool | None = bool(accounts)
        error = ""
    except Exception as exc:  # noqa: BLE001 - one broken channel must not hide the rest
        authenticated = None
        error = f"{type(exc).__name__}: {exc}"[:300]
    return {
        "name": name,
        "label": channel_label(name, agent_cls),
        "authenticated": authenticated,
        "error": error,
        "gateway": gateway,
        "accounts": accounts,
    }


def forget_account(agent_cls: type[BaseChannelAgent], account: str) -> str:
    """Forget the sign-in of *account* of *agent_cls*'s channel on this machine.

    The default account is signed out: the ``clear_*_auth`` tool of an
    agent built for it clears the stored credential (the account at the
    service is not touched).  While Muse-auth is switched off the tool
    leaves the vault entry, and the sign-in would be back once Muse-auth
    is on again: the entry that is there before the tool runs goes
    after it, and only that one (the vault tells an entry stored since
    by its generation).  The account's folder is the channel's own and
    stays, with the state of its gateways, as before a channel had
    accounts.

    A named account is deleted as one step for its gateways
    (:func:`~kiss.agents.third_party_agents._channel_agent_utils.delete_named_account`):
    its sign-in (the tool), its folder (:func:`account_path`) with all
    that is in it, the state of its gateways included, and last its
    vault entry.  A module that keeps its accounts itself deletes each
    of them, ``default`` too, with its ``_remove_workspace``, and no
    tool is called (Slack's workspace: its folder, its vault entry,
    the state of its gateways, a sign-in under way).

    Whether the tool cleared the sign-in is what the tool says: one
    that left it answers with a
    :class:`~kiss.agents.third_party_agents._channel_agent_utils.NotDone`,
    and nothing more is removed then, nor is a tick of the account's
    gateways that is under way kept from saving its state.  The files
    on disk do not tell it: a config the tool left looks like one
    another program wrote again once the tool had deleted it.

    A sign-in that another program saves for the same account while
    the disconnect runs is not kept apart from it by a lock: none that
    both could take outlives the account's folder.  Of the default
    account, what is saved once the tool is through stays whole: the
    vault entry that goes after the tool is the earlier one.  Of a
    named account, what is saved before the folder goes is deleted
    with it, the vault entry too; a sign-in saved in the instant
    between the removal of the folder and that of the vault entry can
    be left without its credential or without its settings, and is
    made again.

    Args:
        agent_cls: The channel's agent class.
        account: The account: ``default``, an account name
            (:func:`.channel_accounts.checked`), or a name the channel
            module's own ``accounts()`` lists (a Slack workspace).

    Returns:
        ``""`` when the sign-in is forgotten, else what the clear tool
        answered when it left the sign-in (WhatsApp's refuses while a
        bridge it did not start is running and for a guest, and says
        so when it cannot delete the session; Signal's when it cannot
        delete the signal-cli store of a named account): the account's
        folder is kept then.

    Raises:
        ValueError: When *account* is none of these, or a link is on
            the way to a config file of it or in the place of that
            file's lock file, and nothing is cleared; the text is for
            the user.
        OSError: When a file of the account's gateways cannot be
            removed, and nothing is cleared (on Windows the lock file
            that a tick under way holds open: the disconnect is
            repeated when the tick has ended), or when the account's
            folder cannot be removed.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
    from kiss.agents.third_party_agents.muse_auth.client import (
        clear_credentials,
        credential_generation,
        vault_has_credentials,
    )

    module = sys.modules[agent_cls.__module__]
    own = _own_accounts(module)
    if own is None or account not in own:
        channel_accounts.checked(account)
    with use_workspace(account):
        for path in _config_paths(module):  # a link on the way to a config file or in the
            config_lock_path(path)  # place of its lock file: refused before the tool clears any
        folder = account_path(module)
        if folder is None:
            module._remove_workspace(account)
            return ""
        (clear,) = (
            tool
            for tool in _agent(agent_cls, account)._get_auth_tools()
            if tool.__name__.startswith("clear_")
        )
        service = _account_service(module, account)
        if account != channel_accounts.DEFAULT:
            answer = delete_named_account(folder, clear, service)
        else:
            left = None  # the vault entry that the tool leaves, as it is before the tool runs
            if not muse_auth_enabled() and vault_has_credentials(service):
                left = credential_generation(service)
            answer = clear()
            if left is not None and not isinstance(answer, NotDone):
                clear_credentials(service, left)
    return str(answer) if isinstance(answer, NotDone) else ""


def disconnect_channel(name: str, account: str = channel_accounts.DEFAULT) -> str:
    """Forget the sign-in of one account of channel *name* on this machine.

    Args:
        name: The channel name, e.g. ``"slack"``.
        account: The account, as the probe's ``accounts`` names it
            (:func:`forget_account`).

    Returns:
        ``""`` when the sign-in is forgotten, else why it is not: the
        channel is unknown, *account* is no account name, what the
        channel's ``clear_*_auth`` tool answered when it refused, or
        what stopped it or the removal of the account's folder.
    """
    if name not in available_channels():
        return f"unknown connector {name!r}"
    try:
        _, agent_cls = _channel_module(name)
        return forget_account(agent_cls, account)
    except Exception as exc:  # noqa: BLE001 - whatever stops the tool is the answer
        return f"{type(exc).__name__}: {exc}"[:300]


def all_channel_statuses(
    timeout: float = PROBE_TIMEOUT_SECONDS, enrolled: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Probe every installed channel agent the caller may run, concurrently.

    The owner runs them all; for a guest of the machine no other than
    those of :func:`~kiss.agents.sorcar.sea_commands.caller_runs_connector`
    is built, asked or listed.

    Args:
        timeout: Seconds to wait for all probes; channels still running
            afterwards are reported with ``authenticated: None``.
        enrolled: Services enrolled in the Muse-auth vault, passed to
            :func:`channel_status`.

    Returns:
        One status dict per channel (see :func:`channel_status`), in
        channel-name order.
    """
    names = [name for name in available_channels() if caller_runs_connector(name)]
    pool = ThreadPoolExecutor(max_workers=_MAX_WORKERS)
    futures = {name: pool.submit(channel_status, name, enrolled) for name in names}
    wait(futures.values(), timeout=timeout)
    pool.shutdown(wait=False, cancel_futures=True)
    results = []
    for name, future in futures.items():
        if future.done() and not future.cancelled():
            results.append(future.result())
        else:
            results.append({
                "name": name,
                "label": channel_label(name),
                "authenticated": None,
                "error": "status check timed out",
                "gateway": False,
                "accounts": [],
            })
    return results


def helper_context(args: list[str]) -> tuple[UserContext | None, list[str]]:
    """Return whom a helper subprocess works for, and its other arguments.

    A first argument ``--guest`` says the process works for a guest, the
    one its environment names (:data:`_GUEST_USER`, :data:`_GUEST_HOME`;
    ``KISS_HOME`` is that guest's store): the process then connects to
    public addresses only and gets the backstops of a daemon that serves
    guests (:func:`kiss.core.guest.install`), so the threads it starts
    run in the guest's context too.  Without the two variables it ends
    without an answer.  Both are the work of the private package
    (:mod:`kiss.core.singularity`): a process that does not have it
    would hold a guest to nothing, so there the flag is refused before
    anything of the guest's is read.

    Args:
        args: The subprocess's command-line arguments.

    Returns:
        The guest's context (``None``: the owner) and *args* without
        the ``--guest`` flag.

    Raises:
        kiss.core.guest.Refused: ``--guest`` in a process without the
            private module ``multiuser.guest``.
    """
    if args[:1] != ["--guest"]:
        return None, args
    if singularity.module("multiuser.guest") is None:
        raise guest.Refused(
            f"This installation is missing {singularity.PACKAGE}.multiuser.guest: "
            "without it no helper process works for a guest."
        )
    guard_proxy.guard_process()
    guest.install()
    ctx = UserContext(os.environ[_GUEST_USER], kiss_home(), Path(os.environ[_GUEST_HOME]))
    return ctx, args[1:]


def main() -> None:
    """Print every channel's status as one JSON array and exit.

    Reads the vault's enrollments first, then switches Muse-auth off
    for this process so building the agents mints and migrates nothing.
    Exits through ``os._exit`` so a probe thread stuck in a hung
    constructor cannot keep the process alive after the answer is out.

    With the arguments ``--disconnect <channel> [<account>]`` it forgets
    the sign-in of that account of the channel instead
    (:func:`disconnect_channel`, with Muse-auth as configured, so the
    vault entry goes too) and prints ``{"error": "..."}``.  With a first
    argument ``--guest`` it does all of the above for a guest, in that
    guest's context (:func:`helper_context`).
    """
    ctx, args = helper_context(sys.argv[1:])
    answer: Any
    with user_context.use(ctx):
        if len(args) in (2, 3) and args[0] == "--disconnect":
            answer = {"error": disconnect_channel(*args[1:])}
        else:
            enrolled = vault_services()
            os.environ["KISS_MUSE_AUTH"] = "0"
            answer = all_channel_statuses(enrolled=enrolled)
    sys.stdout.write(json.dumps(answer) + "\n")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
