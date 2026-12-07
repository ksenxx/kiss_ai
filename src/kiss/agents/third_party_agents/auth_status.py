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
     "gateway": true}

:func:`probe_statuses` runs that subprocess and parses its answer; it
serves the sidebar's Connectors panel and the ``/recommendations`` agent.
The panel's Disconnect button runs the module the same way with
``--disconnect <channel>`` (:func:`disconnect`), which forgets that
channel's sign-in on this machine.

Channels are probed concurrently, each with a deadline: a channel whose
constructor hangs (a network call, a stuck bridge) is reported with
``authenticated: null`` instead of delaying every other row.

A status check must not change anything.  In Muse-auth mode (the
default, see :mod:`kiss.agents.third_party_agents.muse_auth`) building
an agent mints a vault surrogate -- an entry the auth daemon keeps --
and migrates legacy plaintext credentials into the vault.  So the probe
asks the vault once which services are enrolled, then builds the agents
with Muse-auth switched off (``KISS_MUSE_AUTH=0``, which only reads the
legacy credential files); a channel counts as connected when either
source has its credential.

The subprocess works for whoever the caller works for
(:mod:`kiss.core.user_context`): it is started as a trusted helper of
the daemon (:func:`kiss.core.guest.helper`) with ``KISS_HOME`` naming
the caller's store, so a guest's panel shows and forgets the guest's own
sign-ins.  For a guest it runs with Muse-auth off (the credential daemon
is the owner's, and none is started for a guest) and with ``--guest``:
whatever a connector's status check or clear tool connects to, it is a
public address (:func:`kiss.core.guard_proxy.guard_process`), and every
connector is built and asked in the guest's context, as in the daemon.
A connector that is the owner's on this machine (WhatsApp) therefore
shows no guest as connected, and a guest's Disconnect deletes nothing
of it.  The guest's e-mail address and home reach the subprocess in its
environment (:data:`_GUEST_USER`, :data:`_GUEST_HOME`), not on its
command line, which every program of the machine can read.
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
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.agent_dispatch import available_channels
from kiss.agents.third_party_agents import _google_oauth
from kiss.agents.third_party_agents._channel_agent_utils import BaseChannelAgent
from kiss.core import guard_proxy, guest, user_context
from kiss.core.config import kiss_home
from kiss.core.user_context import UserContext

logger = logging.getLogger(__name__)

# Environment variables of a ``--guest`` subprocess: the e-mail address
# of the guest it works for, and the home of that guest's programs.
_GUEST_USER = "KISS_GUEST_USER"
_GUEST_HOME = "KISS_GUEST_HOME"

# Per-run deadline for the whole probe; channels still running when it
# expires are reported as unknown.
PROBE_TIMEOUT_SECONDS = 20.0

# Upper bound for the probe subprocess (the probe gives up on slow
# channels after PROBE_TIMEOUT_SECONDS by itself).
PROBE_PROCESS_TIMEOUT_SECONDS = 45.0


def _run_module(*args: str) -> Any:
    """Run this module as a subprocess and return the JSON of its last output line.

    The subprocess is a helper of the daemon working on the store of
    whoever is current (module docstring).

    Args:
        *args: The command-line arguments (none: the status probe).

    Raises:
        OSError, subprocess.TimeoutExpired, ValueError, IndexError: The
            subprocess did not start, did not finish in
            :data:`PROBE_PROCESS_TIMEOUT_SECONDS`, or printed no JSON.
    """
    env = guest.helper_env()
    for_guest = []
    ctx = user_context.current()
    if ctx is not None:
        for_guest = ["--guest"]
        env[_GUEST_USER], env[_GUEST_HOME] = ctx.user, str(ctx.home)
    with guest.helper():
        proc = subprocess.run(
            [sys.executable, "-m", "kiss.agents.third_party_agents.auth_status", *for_guest, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=PROBE_PROCESS_TIMEOUT_SECONDS,
            check=False,
            env=env,
        )
    return json.loads(proc.stdout.decode("utf-8", "replace").strip().splitlines()[-1])


def probe_statuses() -> list[dict[str, Any]]:
    """Run the auth-status probe subprocess and parse its JSON answer.

    Returns:
        The probe's status list (see :func:`channel_status`); empty when
        the probe failed.
    """
    try:
        data = _run_module()
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        logger.warning("apps auth-status probe failed", exc_info=True)
        return []
    return data if isinstance(data, list) else []


def disconnect(name: str) -> str:
    """Forget channel *name*'s sign-in on this machine, in a subprocess.

    Building the channel's agent means heavy imports, so the daemon
    runs :func:`disconnect_channel` the way it runs the probe.

    Args:
        name: The channel name, e.g. ``"slack"``.

    Returns:
        ``""`` when the sign-in is forgotten, else why it is not.
    """
    try:
        answer = _run_module("--disconnect", name)
        return str(answer["error"])
    except (OSError, subprocess.TimeoutExpired, ValueError, LookupError, TypeError):
        logger.warning("disconnecting %s failed", name, exc_info=True)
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


def channel_status(name: str, enrolled: set[str] | None = None) -> dict[str, Any]:
    """Probe one channel agent's authentication state.

    Args:
        name: The channel name, e.g. ``"slack"``.
        enrolled: Services enrolled in the Muse-auth vault (see
            :func:`vault_services`); a channel whose service is in it is
            connected whatever its credential files say.

    Returns:
        ``{"name", "label", "authenticated", "error", "gateway"}`` where
        ``authenticated`` is ``True``/``False``, or ``None`` when the
        agent could not be built (``error`` then says why), and
        ``gateway`` tells whether the channel has a gateway (poll) mode:
        a chat of it can take tasks and get their results back.
    """
    agent_cls: type | None = None
    gateway = False
    try:
        module, agent_cls = _channel_module(name)
        gateway = callable(getattr(module, "_make_backend", None))
        service = getattr(module, "_SERVICE", None) or _MUSE_SERVICES.get(name, name)
        # The agents are built with Muse-auth off (see ``main``), so a
        # sign-in the vault holds is recognised here.  A Google one is its
        # record file plus its vault entry: an entry alone may be the
        # leftover of an older install.
        if service in _google_oauth.SCOPES:
            in_vault = enrolled is not None and _google_oauth.in_vault(service)
        else:
            in_vault = enrolled is not None and service in enrolled
        authenticated: bool | None = in_vault or bool(agent_cls()._is_authenticated())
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
    }


def disconnect_channel(name: str) -> str:
    """Forget channel *name*'s sign-in on this machine.

    Calls the ``clear_*_auth`` tool of the channel's agent: the stored
    credential (its files, its Muse-auth vault entry) goes; the account
    at the service is not touched.

    Args:
        name: The channel name, e.g. ``"slack"``.

    Returns:
        ``""`` when the tool ran, else why it did not.
    """
    if name not in available_channels():
        return f"unknown connector {name!r}"
    try:
        _, agent_cls = _channel_module(name)
        (clear,) = (
            tool for tool in agent_cls()._get_auth_tools() if tool.__name__.startswith("clear_")
        )
        clear()
    except Exception as exc:  # noqa: BLE001 - whatever stops the tool is the answer
        return f"{type(exc).__name__}: {exc}"[:300]
    return ""


def all_channel_statuses(
    timeout: float = PROBE_TIMEOUT_SECONDS, enrolled: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Probe every installed channel agent concurrently.

    Args:
        timeout: Seconds to wait for all probes; channels still running
            afterwards are reported with ``authenticated: None``.
        enrolled: Services enrolled in the Muse-auth vault, passed to
            :func:`channel_status`.

    Returns:
        One status dict per channel (see :func:`channel_status`), in
        channel-name order.
    """
    names = available_channels()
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
            })
    return results


def main() -> None:
    """Print every channel's status as one JSON array and exit.

    Reads the vault's enrollments first, then switches Muse-auth off
    for this process so building the agents mints and migrates nothing.
    Exits through ``os._exit`` so a probe thread stuck in a hung
    constructor cannot keep the process alive after the answer is out.

    With the arguments ``--disconnect <channel>`` it forgets that
    channel's sign-in instead (:func:`disconnect_channel`, with
    Muse-auth as configured, so the vault entry goes too) and prints
    ``{"error": "..."}``.  A first argument ``--guest`` says the
    process works for a guest, the one its environment names
    (:data:`_GUEST_USER`, :data:`_GUEST_HOME`; ``KISS_HOME`` is that
    guest's store): it then connects to public addresses only and does
    all of the above in that guest's context, with the backstops of a
    daemon that serves guests (:func:`kiss.core.guest.install`), so the
    probe threads run in the context too.  Without the two variables it
    ends without an answer.
    """
    args = sys.argv[1:]
    ctx = None
    if args[:1] == ["--guest"]:
        guard_proxy.guard_process()
        guest.install()
        ctx = UserContext(os.environ[_GUEST_USER], kiss_home(), Path(os.environ[_GUEST_HOME]))
        args = args[1:]
    answer: Any
    with user_context.use(ctx):
        if len(args) == 2 and args[0] == "--disconnect":
            answer = {"error": disconnect_channel(args[1])}
        else:
            enrolled = vault_services()
            os.environ["KISS_MUSE_AUTH"] = "0"
            answer = all_channel_statuses(enrolled=enrolled)
    sys.stdout.write(json.dumps(answer) + "\n")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
