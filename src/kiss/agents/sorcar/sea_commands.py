# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Slash-command registry for Sorcar Extension Agents (SEAs), and their launcher.

A SEA named ``xxx`` is a folder ``xxx/`` that contains the file
``xxx_sea.py`` or its compiled Python module, which defines one subclass of
:class:`kiss.agents.seas.base.base_sea.BaseSea` — plus whatever helper
modules and data files the SEA needs.  Every such folder visible to
the daemon is exposed as a chat command named after the folder:
``/xxx``.  When a user submits a prompt that starts with ``/xxx`` —
optionally followed by whitespace and free-form text — the daemon runs
the SEA directly on the trailing text (:func:`slash_command_task`):
the same run ``run_agent(agent="xxx", task=text)`` makes.  Two special
prompts do not run the SEA: ``/xxx help`` answers with the SEA's
``description()``, and ``/xxx check`` loads the SEA and reports its
effective settings, model, tools and sample prompt — or the first
error (see :func:`help_text_if_command`, :func:`sea_check`).

This module is also the launcher: :func:`load_sea` executes a SEA file
(with the one loader
:func:`kiss.agents.sorcar.sea_settings.execute_python_file`) and
instantiates its class; the ``base_*`` functions (:func:`base_settings`,
:func:`base_prompt`, :func:`base_system_prompt`, :func:`base_tools`,
:func:`base_tool_call_hook`, :func:`base_llm_call_hook`,
:func:`base_llm_response_hook`) apply the
method of every class of the SEA's inheritance chain, base class first
— so a SEA extends another by deriving from its class, and never calls
``super()``; :func:`evaluate_sea` bundles them into a run's
configuration (a :class:`SeaRun`); :func:`sea_settings` gives the
dispatcher the effective settings.

The registry is built from four sources, in decreasing precedence:

1. ``src/kiss/agents/third_party_agents/`` (highest precedence,
   discovered through the ``kiss.agents.third_party_agents`` package).
2. The folders listed one per line in ``$KISS_HOME/SEAS.md`` (the
   Sorcar home's ``SEAS.md``).  Later lines in the file override earlier
   lines — i.e. the folder at the bottom of ``SEAS.md`` beats the one
   at the top when both contain the same command name.  Blank lines
   and lines starting with ``#`` are ignored; ``~`` and environment
   variables in a folder path are expanded.
3. ``src/kiss/agents/seas/`` (the bundled SEAs that extend Sorcar
   itself, e.g. ``/merge``; discovered through ``kiss.agents.seas``),
   then the ``seas`` folder of the private package, in an installation
   that has it (:mod:`kiss.core.singularity`).
   Any ``SEAS.md`` folder that ships a file of the same name replaces
   the bundled one.
4. The built-in SEAs of :data:`BUILTIN_COMMANDS` (``/cron``,
   lowest precedence).

The registry is refreshed lazily on every lookup and, in the daemon,
proactively by a background polling watcher (see
:func:`start_registry_watcher`) so edits to ``SEAS.md`` — or the
appearance/removal of SEA folders in any of its folders — take
effect while the daemon is running.

A registered SEA whose ``register_as_model()`` returns ``True`` is
also a *model-picker entry*: :func:`model_seas` lists such SEAs under
their command names and the daemon offers them in the model picker
next to the real models.  Picking one lays the SEA under every task of
the tab (on the model its ``model`` setting names, else the default
model), so a ``/xxx`` command or a ``run_agent`` child run on that tab
keeps its routing protocol (``system_prompt()``) and runs its own SEA
on top (see :func:`sea_layers` and :mod:`kiss.agents.sorcar.sea_apply`).

Locking: two module locks, always acquired in the order
``_notify_lock`` -> ``_lock``.  ``_lock`` guards the registry and the
subscriber list; ``_notify_lock`` wraps the delivery of a changed
snapshot to the subscribers (:func:`_publish`) so they see snapshots
in the order they were published.  Nothing calls
:func:`refresh_registry` while holding ``_lock``.  The folders are
read under no lock; a rescan that started before the last published
one is dropped instead of published.
"""

from __future__ import annotations

import contextvars
import dis
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import itertools
import json
import logging
import operator
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from pathlib import Path
from types import MethodDescriptorType, MethodType
from typing import Any

from kiss.agents.seas.base import PROMPT_ONLY_GUEST_REASON, ROUTER_GUEST_REASON
from kiss.agents.seas.base.base_sea import BaseSea, ChannelSea
from kiss.agents.sorcar.sea_files import (
    SEA_SUFFIXES,
    installed_sea,
    is_sea_filename,
    is_sea_path,
)
from kiss.agents.sorcar.sea_settings import (
    _MID_IMPORT,
    SEA_BASES,
    SOURCE,
    SeaError,
    declares_hidden,
    execute_python_file,
    expand_user,
    file_revision,
    file_stamp,
    imported_revision,
    is_stop,
    parsed_sea,
    refresh_imported_module,
    resolve_settings,
    safe_message,
    script_name,
)
from kiss.core import guard_proxy, guest, singularity, user_context
from kiss.core.config import machine_home
from kiss.core.llm_reply import LLMReply
from kiss.core.locked import locked, locked_call
from kiss.core.stop_signal import stop_requested
from kiss.core.tool_interrupt import call_without_injection
from kiss.core.tool_verdict import ALLOW, Verdict

logger = logging.getLogger("kiss.sea_commands")

BASE_FOLDER = "base"
"""The folder of ``base_sea.py`` (:class:`BaseSea` itself, no SEA): never a command."""

# Command names must be ASCII letters, digits, ``_`` or ``-``.  A file
# whose stem breaks this rule (``foo.bar_sea.py``, ``spaced name_sea.py``)
# is silently ignored: the frontend autocomplete recognises the same
# character class, and _split_slash_command / :func:`get_command` would
# refuse it downstream anyway.
_COMMAND_NAME_CHARS = r"[A-Za-z0-9_-]+"
_COMMAND_NAME_RE = re.compile(rf"^{_COMMAND_NAME_CHARS}\Z")  # ``$`` would pass "name\n"
# A prompt that invokes a command: ``/<name>`` at the very first character,
# then whitespace (or the end) and the sub-task text.
_SLASH_RE = re.compile(rf"/({_COMMAND_NAME_CHARS})(?:\s+(.*))?\Z", re.S)
# A text that names a command: ``/<name>`` at its start or after whitespace,
# an opening bracket, a quote or Markdown emphasis, and not a path, a URL or
# a Markdown link target (``~/x``, ``a/x``, ``/x/``, ``/x.py``, ``/x?q=1``,
# ``/x#a``, ``[t](/x)``).
_MENTION_RE = re.compile(
    rf"(?<![^\s(\[\"'`*\u201c\u2018])(?<!\]\()/({_COMMAND_NAME_CHARS})(?![\w/-]|[.?#]\w)"
)

# Poll interval for the background watcher, in seconds.
_WATCHER_POLL_SECONDS = 2.0

# In-memory registry: ``{command_name: absolute_path_to_sea_file}``.
_registry: dict[str, Path] = {}

# Guards ``_registry`` and ``_subscribers`` (RLock so a subscriber
# callback that itself calls :func:`list_commands` cannot deadlock).
_lock = threading.RLock()

# Serialises the delivery of a changed snapshot to the subscribers
# (:func:`_notify`) so they receive snapshots in the order they were
# published: without it two concurrent rescans could deliver snapshot
# B before A and leave every subscriber on the stale list A for good
# (the ``_last_broadcast`` dedupe then suppresses the correcting
# rescan).  Taken only by a rescan with something to deliver: one whose
# snapshot is the last broadcast (a task thread's ``get_command`` miss,
# mostly) returns at once instead of waiting out a slow subscriber (the
# daemon's reads history.db, which a write-locked database stalls for
# SQLite's 30 s busy timeout).
#
# LOCK ORDER: ``_notify_lock`` -> ``_lock``.  ``_notify_lock`` is held
# through the callback loop; ``_lock`` is only ever taken inside it or
# on its own.  No function may call :func:`refresh_registry` while
# holding ``_lock``.  RLock so a subscriber that re-enters
# :func:`refresh_registry` (e.g. through :func:`get_command` on a miss)
# does not self-deadlock.
_notify_lock = threading.RLock()


@dataclass(eq=False)
class _Subscription:
    """One :func:`subscribe` call: its callback, and whether :func:`unsubscribe` has not
    removed it since.  A delivery under way reads ``active`` before it calls the callback,
    and a later subscription of the same callback is another object."""

    callback: Callable[[list[str]], None]
    active: bool = True


# Callbacks invoked (under ``_notify_lock`` but outside ``_lock``)
# whenever the registry changes.
_subscribers: list[_Subscription] = []

# Last snapshot broadcast to subscribers.  Deduplicates identical
# rescans so the daemon does not spam clients with unchanged lists.
# ``None`` once a Stop interrupted a broadcast before every subscriber
# had it (:func:`_publish`): the next rescan broadcasts whatever it
# finds, an empty registry included.
_last_broadcast: tuple[str, ...] | None = ()

# Numbers the rescans in the order they start (``next`` of the C counter
# is atomic), and the number of the last rescan published (guarded by
# ``_lock``): a rescan that started before the published one is stale
# and is dropped, so the registry never goes back to an older scan.
_scan_numbers = itertools.count(1)
_published_scan = 0

# The number of the rescan whose snapshot is ``_last_broadcast`` (guarded
# by ``_lock``): the delivery of an earlier one ends, also when the names
# of the two are the same (the sources changed and changed back).
_broadcast_scan = 0

# What the ``register_as_model()`` verdict cache watches of a
# dependency of a SEA: the (mtime_ns, size, inode) of a file, the
# script a ``sea_class("name")`` command name resolves to, or whether
# a module binds a name (``(module, name)``) a failed load missed.
_Watched = Path | str | tuple[str, str]
_Reading = tuple[int, int, int] | Path | bool | None

# ``register_as_model()`` verdict per SEA script, keyed by path and
# stamped with the (mtime_ns, size, inode) of the script and of every
# file its class derives from (:func:`_base_stamps`), so an edit or a
# replacement of any of them is re-read, and with the script every
# command name its load resolved to (:func:`_reading`).  Guarded by
# ``_lock``.
_model_sea_cache: dict[Path, tuple[dict[_Watched, _Reading], bool]] = {}

# ``bases``: while :func:`_registers_as_model` loads a SEA on this
# thread, the dict every :func:`sea_class` call of that load records
# what it read in before running anything (``None`` outside such a
# load): the stamp of the file it was asked for, loaded or not, and
# the script its command name resolved to.  A load that fails in a
# base is stamped with that base too, so its repair (the child
# untouched) is re-read.  ``imported``: likewise the file of every
# module the load imports the ordinary way (:class:`_PickerImports`),
# stamped before it runs; read when the load fails, so a parent that
# breaks the child's first ``from parent import Parent`` is re-read
# once repaired (a load that succeeds is stamped from its class's
# bases instead, :func:`_base_stamps`).  A module no finder finds is
# recorded under its name: no file names it, so a load that fails
# after looking for one is not cached.
_picker_load = threading.local()


class _PickerImports(importlib.abc.MetaPathFinder):
    """Records, on ``sys.meta_path``, the files a model-picker load imports the ordinary way.

    Asked for every module not yet in ``sys.modules``.  Outside a
    picker load it finds nothing (the regular finders follow).  During
    the picker load running on this thread (``_picker_load``) it asks
    the finders that follow it, in their order, and answers with the
    first spec one of them gives: what the import would have found,
    each finder asked once (one that answers a name a single time
    still serves it).  The file of that spec is noted in the load's
    ``imported`` map, with its revision as it is before the module
    runs; a name none of them resolves is noted as such.

    Such a name is passed on (``None``), so the import asks those
    finders a second time before it gives up.  The search cannot be
    ended here instead: ``importlib.util.find_spec()`` answers
    ``None`` for a module that is not there, and code that probes for
    an optional module that way must load in the picker as it does
    anywhere else.
    """

    def find_spec(
        self, fullname: str, path: Any, target: Any = None
    ) -> importlib.machinery.ModuleSpec | None:
        """Give the spec the finders after this one find for *fullname* on *path*, noting
        its Python module file, or note that none of them finds the module.

        Raises:
            ImportError: The one a later finder refuses the name with.
        """
        imported = getattr(_picker_load, "imported", None)
        if imported is None:
            return None
        # Every later finder, not the path finder alone: that one knows no built-in
        # module and none that a library's own finder serves, so the first import of
        # one in the process (``traceback`` imports ``_suggestions`` to format the first
        # ``ImportError``) was noted as a module not found, and the failed load was not
        # cached.
        finders = list(sys.meta_path)
        spec = None
        for finder in finders[finders.index(self) + 1 :] if self in finders else finders:
            find = getattr(finder, "find_spec", None)
            if find is None:
                continue
            try:
                spec = find(fullname, path, target)
            except ImportError:  # refused: as absent as a module nobody finds
                imported[fullname] = None
                raise
            if spec is not None:
                break
        if spec is None:
            imported[fullname] = None
        elif spec.origin is not None and spec.origin.endswith(SEA_SUFFIXES):
            # What the verdict cache watches of a file (:func:`_reading`:
            # an ``access`` and a ``stat``), not :func:`parsed_sea`: a
            # load's first ``import`` of a library would otherwise
            # parse and memoise every module of it.
            file = Path(spec.origin)
            imported[file] = _reading(file)
        return spec


sys.meta_path.insert(0, _PickerImports())

# Watcher-thread coordination.
_watcher_thread: threading.Thread | None = None
# The running poller's own stop event (one per thread: a stopped poller
# still finishing a scan must not resume on a successor's cleared flag).
_watcher_stop: threading.Event | None = None


def seas_md_path() -> Path:
    """Return the path to ``SEAS.md`` in the current KISS home.

    Resolved on every call so tests that redirect ``$KISS_HOME`` see
    their own file.
    """
    return machine_home() / "SEAS.md"


def _package_dir(package: str) -> Path | None:
    """Return the on-disk path of a bundled SEA package.

    Located through the import system so an editable install or a
    zipped install both work; returns ``None`` when the package is
    absent (test harnesses that trim optional packages).

    Args:
        package: Dotted package name, e.g. ``"kiss.agents.seas"``.
    """
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def _third_party_dir() -> Path | None:
    """Return the on-disk path of the bundled third-party agents dir."""
    return _package_dir("kiss.agents.third_party_agents")


def _seas_dir() -> Path | None:
    """Return the on-disk path of the bundled ``kiss.agents.seas`` dir."""
    return _package_dir("kiss.agents.seas")


def _private_seas_dir() -> Path | None:
    """Return the on-disk path of the private package's ``seas`` dir, ``None`` in a release."""
    package = singularity.module("seas")
    return None if package is None else Path(package.__file__).parent


def sea_script_in(sea_dir: Path) -> Path:
    """Find the entry module of *sea_dir*, or return its expected source path.

    Prefer ``xxx/xxx_sea.py``, then a compatible native extension, then
    ``xxx/xxx_sea.pyc`` (:func:`~kiss.agents.sorcar.sea_files.installed_sea`).
    Never turn a stale ``__pycache__`` into a command.
    """
    return installed_sea(sea_dir / f"{sea_dir.name}_sea.py")


def _scan_folder(folder: Path) -> dict[str, Path]:
    """Return ``{command_name: absolute_path}`` for every SEA in *folder*.

    A SEA is a sub-folder ``xxx/`` of *folder* that contains the script
    ``xxx_sea.py`` or its compiled form (:func:`sea_script_in`); its name is
    the command name.  Loose ``*_sea.py`` files directly inside
    *folder* are NOT commands.  Silently skips folders that are
    missing, unreadable, or not a directory: a stale ``SEAS.md`` entry
    must not break the daemon.

    Args:
        folder: The directory to scan.

    Returns:
        Mapping from command name (sub-folder name) to the absolute,
        resolved SEA-script path.  An underscore-prefixed folder is a
        valid command (``_helper/_helper_sea.py`` becomes ``/_helper``);
        only names outside ``[A-Za-z0-9_-]``, the :data:`BASE_FOLDER`
        and scripts whose ``settings`` declare ``"hidden": True``
        (:func:`~kiss.agents.sorcar.sea_settings.declares_hidden`) are
        skipped.
    """
    out: dict[str, Path] = {}
    try:
        entries = list(folder.iterdir())
    except OSError:
        return out
    for sea_dir in entries:
        command = sea_dir.name
        # Reject folder names that would produce a command name outside
        # the ``[A-Za-z0-9_-]`` alphabet the parser and the autocomplete
        # accept — ``foo.bar/`` and ``space name/`` are silently skipped
        # rather than surfacing as commands that cannot be typed.
        if not _COMMAND_NAME_RE.match(command) or command == BASE_FOLDER:
            continue
        path = sea_script_in(sea_dir)
        try:
            if not path.is_file() or declares_hidden(path):
                continue
        except OSError:
            continue
        try:
            out[command] = path.resolve()
        except OSError:
            out[command] = path.absolute()
    return out


BUILTIN_COMMANDS: dict[str, str] = {"cron": "kiss.agents.sorcar.cron_agent"}
"""SEAs that are modules of the framework, by command name.

``/cron`` is the scheduled-automations agent
(:mod:`kiss.agents.sorcar.cron_agent`): the same script
``run_agent(agent="cron")`` dispatches, registered so one lookup —
:func:`list_commands` — knows every name a task may run.
"""


_OWN_INSTRUCTIONS = "edits AGENTS.md of the caller's own store"

GUEST_SEAS: dict[str, str] = {
    "sorcar": "the plain session: settings only",
    "write": PROMPT_ONLY_GUEST_REASON,
    "devtools": PROMPT_ONLY_GUEST_REASON,
    "bestrouter": ROUTER_GUEST_REASON,
    "brbestrouter": ROUTER_GUEST_REASON,
    "orbestrouter": ROUTER_GUEST_REASON,
    "sh": "its command runs through the Bash tool, in the guest's sandbox",
    "merge": "git through kiss.core.processes, in the guest's sandbox",
    "remember": _OWN_INSTRUCTIONS,
    "forget": _OWN_INSTRUCTIONS,
    "recommendations": (
        "its tools read the caller's own task rows, memory pages and store, and the apps "
        "of GUEST_CONNECTORS in the guarded helper; they write the list and the click "
        "record of that store, where an app that is read may renew the caller's sign-in"
    ),
}
"""The bundled SEAs of ``kiss.agents.seas`` a guest of the machine may run, each with the reason.

A SEA is code that runs inside the daemon, under the owner's account:
a guest runs one only when it reads no file, starts no program and
opens no connection of its own, or does so through the tools and
wrappers that check a guest (:mod:`kiss.core.guest`).  One whose own
tools read and write for a guest (``recommendations``) names every
file by the caller's home (:func:`kiss.core.config.kiss_home`: the
guest's store, which its tools change only while it is held open, and
where it starts no thread that goes on writing after the run: a
guest's run reads the memory pages without the search, whose index is
written by one), takes from the
history the caller's own rows
(:func:`kiss.server.access.caller_rows_sql`) and leaves the connectors
to the daemon's helper processes (the status probe and the message
collector of :mod:`kiss.agents.third_party_agents`), which work in the
guest's context, connect to public addresses only, and build and ask
the connectors a guest may run and no other
(:func:`caller_runs_connector`); one that is asked may renew the
guest's own sign-in record in the guest's store, as in any task of
the guest's.  That is what its tools read: the
chat a run is typed in is sent with it as with every task, the earlier
tasks of that chat the caller may read.  Every other
bundled SEA does file, process or database work of its own (the paper
and patent agents, ``coding``, the memory jobs), answers from a
task named by its id (``ask``, ``task_update``: their tool reads what
the user it runs for may read, and no run of them is offered a guest),
or works on the machine itself (``machine``, ``install``, the sync
agents, ``ccxbestrouter``'s command-line models).  The private
package lists the ones of its ``seas`` folder in its own ``GUEST_SEAS``
(:func:`_private_guest_seas`), and names the built-in command it
keeps for each guest apart, ``cron`` (:func:`_guest_commands`).
"""

GUEST_CONNECTORS = frozenset({
    "bluebubbles", "brave", "discord", "feishu", "firecrawl", "gcal", "gdocs", "gdrive",
    "github", "gmail", "googlechat", "gsheets", "homeassistant", "matrix", "mattermost",
    "msteams", "nextcloud", "nostr", "notion", "ntfy", "phone", "simplex", "slack", "sms",
    "telegram", "tlon", "twitch", "wecom",
})
"""The bundled connectors of ``kiss.agents.third_party_agents`` a guest's task may run.

Each talks to its service from Python's sockets with the sign-in of
the caller's own store, and the connectors' shared code keeps a guest's
connections to public addresses.  Not listed: a connector that reads a
store of the OS account (``imessage``, ``whatsapp``, ``overleaf``),
runs a program of its own (``signal``, ``muse_auth``), listens on a
port or speaks from a C library or a protocol the guard does not see
(``postgres``, ``email``, ``irc``, ``webhook``, ``a2a``, ``oai``,
``synology``, ``dingtalk``, ``line``, ``qq``, ``weixin``, ``zalo``).
"""


def caller_runs_connector(name: str) -> bool:
    """Tell whether whoever is current may run the bundled connector *name*.

    The owner runs every connector.  A guest of the machine
    (:mod:`kiss.core.guest`) runs those of :data:`GUEST_CONNECTORS`:
    the status probe and the message collector, which work for a guest
    outside a task (helper processes of the daemon), build and ask no
    other.

    Args:
        name: The connector's folder name, e.g. ``"slack"``.
    """
    return not guest.active() or name in GUEST_CONNECTORS


def _private_seas(private: bool) -> dict[str, Path]:
    """Return ``{command_name: script_path}`` for the private package's ``seas`` folder, with
    *private* where it is installed."""
    folder = _private_seas_dir() if private else None
    return {} if folder is None else _scan_folder(folder)


def _private_guest_seas() -> dict[str, str]:
    """Return the private package's own :data:`GUEST_SEAS`; empty in a release."""
    package = singularity.module("seas")
    return {} if package is None else package.GUEST_SEAS


@singularity.takes_over("multiuser.user_cron")
def _guest_commands() -> frozenset[str]:
    """Return the commands of :data:`BUILTIN_COMMANDS` a guest of the machine may run.

    None on a machine of one user: each works on the machine's own
    files.  The private package names ``cron`` where it keeps a
    schedule for each guest.
    """
    return frozenset()


def _guest_script(sea_path: Path) -> Path | None:
    """Return the script the package ships that *sea_path* leads to, if a guest may run it.

    By its real path, in the package: what the name *sea_path* leads to
    a moment later is a guest's to choose (a link in a folder of
    theirs), this path is not.
    """
    script = sea_path.resolve()
    name = script.parent.name
    for folder, names in (
        (_seas_dir(), GUEST_SEAS),
        (_private_seas_dir(), _private_guest_seas()),
        (_third_party_dir(), GUEST_CONNECTORS),
    ):
        if folder is None or name not in names:
            continue
        if script == sea_script_in(folder.resolve() / name):
            return script
    builtins = _builtin_commands()
    if any(script == builtins.get(command) for command in _guest_commands()):
        return script
    return None


def _not_for_guests(sea_path: Path) -> str:
    """Return the refusal of the SEA script *sea_path* for a guest of the machine."""
    allowed = sorted(
        {*GUEST_SEAS, *_private_guest_seas(), *GUEST_CONNECTORS, *_guest_commands()}
    )
    return (
        f"{sea_path.name} is not an agent a guest of this machine may run; "
        f"a guest runs: {', '.join(allowed)}"
    )


def guest_sea_refusal(sea_path: Path) -> str:
    """Return ``''`` when whoever is current may run the SEA script *sea_path*, else why not.

    Always ``''`` for the owner.  A guest of the machine
    (:mod:`kiss.core.guest`) runs the bundled SEAs of
    :data:`GUEST_SEAS` and the bundled connectors of
    :data:`GUEST_CONNECTORS`, by the script the package ships: never a
    script given by its path, found in a work folder or listed in the
    owner's ``SEAS.md``, which would be code a guest can write, or code
    nobody checked, loaded into the daemon.  The answer is about what
    *sea_path* leads to now; :func:`load_sea` executes the script it
    checked itself, not that name once more.

    Args:
        sea_path: The script about to be executed.
    """
    if not guest.active() or _guest_script(sea_path) is not None:
        return ""
    return _not_for_guests(sea_path)


def _builtin_commands() -> dict[str, Path]:
    """Return ``{command_name: script_path}`` for :data:`BUILTIN_COMMANDS`.

    The modules are located, not imported.
    """
    out: dict[str, Path] = {}
    for command, module in BUILTIN_COMMANDS.items():
        spec = importlib.util.find_spec(module)
        if spec is not None and spec.origin:
            out[command] = Path(spec.origin).resolve()
    return out


def _scan_sources(user_folders: Iterable[Path], private: bool = True) -> dict[str, Path]:
    """Return ``{command_name: script_path}`` merged from every source, in registry precedence.

    The built-in scripts (:data:`BUILTIN_COMMANDS`), the bundled
    ``seas/`` folder, the private package's ``seas/`` folder (with
    *private*, where it is installed; :func:`_private_seas`), *user_folders* (the ``SEAS.md``
    folders, top line first) and the bundled ``third_party_agents/``
    folder, each source overwriting the ones before it
    (:func:`refresh_registry`).
    """
    seas_dir = _seas_dir()
    merged = _builtin_commands() | ({} if seas_dir is None else _scan_folder(seas_dir))
    merged.update(_private_seas(private))
    for folder in (*user_folders, _third_party_dir()):
        if folder is not None:
            merged.update(_scan_folder(folder))
    return merged


def bundled_commands(private: bool = True) -> dict[str, Path]:
    """Return ``{command_name: script_path}`` for every command the checkout ships.

    The registry's sources and precedence (:func:`_scan_sources`)
    without the user's ``SEAS.md`` folders.

    Args:
        private: Include the SEAs of the private package, where it is
            installed.  ``False`` gives the same commands on every
            machine: the deterministic list ``sea docs`` renders.
    """
    return _scan_sources((), private)


def _read_seas_md_folders() -> list[Path]:
    """Return the folder list from ``SEAS.md``, top to bottom.

    Blank lines, lines starting with ``#``, and comment tails after
    an unquoted ``#`` are ignored.  ``~`` and environment variables
    are expanded.  Relative paths are resolved against the user's
    home directory so a bare ``my-seas`` behaves the same across
    working directories.

    Returns:
        The folders in file order.  An unreadable / missing
        ``SEAS.md`` yields an empty list.
    """
    path = seas_md_path()
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    folders: list[Path] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # An inline ``  # comment`` tail is stripped only when there
        # is at least one whitespace character before the ``#`` — a
        # bare ``#`` inside a folder name (rare, but ``chan#01`` on
        # some filesystems) is preserved.  We deliberately do NOT
        # shlex-split: doing so mangles common unquoted paths such as
        # ``C:\Users\alice\seas`` on Windows.  A folder name that
        # contains whitespace works verbatim.
        idx = re.search(r"\s#", line)
        folder_text = line[: idx.start()] if idx else line
        folder_text = folder_text.strip()
        if not folder_text or "\0" in folder_text:
            continue  # no path holds a NUL byte (what a file a crash cut short is filled with)
        expanded = os.path.expandvars(os.path.expanduser(folder_text))
        candidate = Path(expanded)
        if not candidate.is_absolute():
            candidate = Path.home() / candidate
        folders.append(candidate)
    return folders


def refresh_registry() -> list[str]:
    """Rebuild the command registry from every source, applying precedence.

    Precedence (highest wins):

    1. ``src/kiss/agents/third_party_agents/`` (the bundled channel SEAs).
    2. Folders in ``$KISS_HOME/SEAS.md``, from bottom line to top line.
    3. ``src/kiss/agents/seas/`` (the bundled Sorcar-extending SEAs).

    Concretely: the merge walks the sources from LOWEST precedence to
    HIGHEST (the built-in scripts, bundled and private ``seas/``, then top-of-file
    SEAS.md entries, third-party last) and lets each source overwrite
    the previous one (:func:`_scan_sources`), so the highest source
    ends up in the registry.

    Rescans run concurrently and hold no lock while they read the
    folders, so one stuck on a slow folder delays no other.  Each is
    numbered when it starts and published only if no later-started
    rescan was published first (:func:`_publish`): an older scan never
    replaces a newer one.

    Returns:
        The sorted list of command names now installed.  Subscribers
        registered via :func:`subscribe` are invoked (under
        ``_notify_lock``, outside ``_lock``) when the list differs
        from the previous broadcast, in publish order.
    """
    scan = next(_scan_numbers)
    return _publish(scan, _scan_sources(_read_seas_md_folders()))


def _publish(
    scan: int, merged: dict[str, Path], unless: threading.Event | None = None
) -> list[str]:
    """Install rescan number *scan*'s *merged* as the registry; notify the subscribers of a change.

    Compare-and-swap under ``_lock`` (:func:`_swap_registry`) so two
    concurrent rescans can never both observe the old
    ``_last_broadcast`` and fire the same notification twice, and a
    rescan older than the one last published is dropped, as is one
    whose poller was stopped meanwhile (*unless*).  A changed
    snapshot is delivered under ``_notify_lock`` (order:
    ``_notify_lock`` -> ``_lock``), one delivery at a time, each
    ended as soon as a later snapshot is published
    (:func:`_notify`), so snapshots reach subscribers in publish
    order; a rescan with nothing to deliver never waits for a
    delivery.  ``_lock`` itself is released before the callbacks run
    so a subscriber that calls back into the module — e.g.
    :func:`list_commands` — cannot deadlock.  Both locks are taken
    through :func:`locked_call` because a task thread rescans too
    (:func:`get_command` on a miss) and the runner's Stop injection
    must not leak them.  That Stop can also land after
    ``_last_broadcast`` was advanced for a snapshot nobody delivered:
    inside a callback, waiting for ``_notify_lock``, or still in the
    swap, between the advance and its return.  The broadcast is then
    forgotten (:func:`_forget_broadcast`) before the Stop propagates,
    so the next rescan repeats it instead of deduplicating it away for
    good.
    """
    try:
        snapshot, subscriptions = locked_call(_lock, _swap_registry, scan, merged, unless)
        if subscriptions:
            locked_call(_notify_lock, _notify, scan, snapshot, subscriptions)
    except BaseException:
        locked_call(_lock, _forget_broadcast)
        raise
    return snapshot


def _notify(scan: int, snapshot: list[str], subscriptions: list[_Subscription]) -> None:
    """Deliver rescan *scan*'s *snapshot* to *subscriptions* unless a later one was published
    since; the caller holds ``_notify_lock``.  The later one's rescan delivers its own
    snapshot after this lock is released; this one, delivered after it, would leave every
    subscriber on the older list.  Checked before each callback: one that rescans (the lock
    is reentrant) has delivered the later snapshot to them all by the time it returns.  A
    subscription removed since the snapshot was published (while the delivery waited for
    the lock or for an earlier callback) is passed over."""
    for subscription in subscriptions:
        if not locked_call(_lock, _is_last_broadcast, scan):
            return
        if not subscription.active:
            continue
        try:
            subscription.callback(list(snapshot))
        except Exception:  # pragma: no cover - subscribers own errors
            logger.debug("SEA registry subscriber failed", exc_info=True)


def _is_last_broadcast(scan: int) -> bool:
    """Whether rescan *scan* published the last snapshot for delivery; the caller holds
    ``_lock``."""
    return _broadcast_scan == scan


def _forget_broadcast() -> None:
    """Mark the last broadcast undelivered so the next rescan notifies whatever it finds."""
    global _last_broadcast
    _last_broadcast = None


def _swap_registry(
    scan: int, merged: dict[str, Path], unless: threading.Event | None = None
) -> tuple[list[str], list[_Subscription]]:
    """Replace the registry with rescan *scan*'s *merged*; return the snapshot and whom to tell.

    A rescan that started before the last published one is stale: the
    registry is kept and nobody is notified.  Nor does a poller's
    rescan count once the poller is stopped (*unless*, its stop event,
    which :func:`stop_registry_watcher` sets under ``_lock`` too):
    whoever stopped it waited a few seconds for it at most, and may
    have gone on to another registry since (a test's, read from
    another ``SEAS.md``).
    """
    global _last_broadcast, _published_scan, _broadcast_scan
    if scan < _published_scan or (unless is not None and unless.is_set()):
        return sorted(_registry), []
    _published_scan = scan
    _registry.clear()
    _registry.update(merged)
    snapshot = sorted(_registry)
    snapshot_tuple = tuple(snapshot)
    if snapshot_tuple == _last_broadcast:
        return snapshot, []
    _broadcast_scan = scan
    _last_broadcast = snapshot_tuple
    return snapshot, list(_subscribers)


@locked(_lock)
def _registered_names() -> list[str]:
    """Return the sorted registry names (empty before the first rescan)."""
    return sorted(_registry)


@locked(_lock)
def _registered_path(name: str) -> Path | None:
    """Return the registered script of command *name*, or ``None``."""
    return _registry.get(name)


@locked(_lock)
def _cold() -> bool:
    """Return whether the registry is empty: no rescan has filled it yet."""
    return not _registry


def _warm_path(name: str) -> Path | None:
    """Return the registered script of command *name*, or ``None``, from the registry as it
    is: only an empty one is rebuilt first (a cold start, as :func:`list_commands` does).

    Unlike :func:`get_command` a miss does not rescan the folders, and unlike
    :func:`list_commands` no name is sorted: a dict lookup once the registry is filled.
    """
    if _cold():
        refresh_registry()
    return _registered_path(name)


@locked(_lock)
def _registered_entries() -> list[tuple[str, Path]]:
    """Return the ``(name, script)`` registry entries sorted by name."""
    return sorted(_registry.items())


def list_commands() -> list[str]:
    """Return the sorted list of currently-registered command names.

    Rebuilds the registry when it is empty so standalone callers
    (tests, CLI helpers) never see a stale-empty snapshot before the
    daemon watcher has run its first pass.
    """
    return _registered_names() or refresh_registry()


def registered_entries() -> list[tuple[str, Path]]:
    """Return the sorted ``(name, script)`` entries of every registered command.

    One registry read; rebuilds an empty registry like :func:`list_commands`.
    """
    entries = _registered_entries()
    if not entries:
        refresh_registry()
        entries = _registered_entries()
    return entries


def get_command(name: str) -> Path | None:
    """Resolve *name* (e.g. ``"slack"``) to the SEA script path.

    Returns ``None`` when the name is not registered.  Rebuilds the
    registry on a miss so a SEA created after the daemon started (or
    a stale in-memory copy) does not surface a spurious "unknown
    command" the very first time it is used.
    """
    hit = _registered_path(name)
    if hit is not None:
        return hit
    refresh_registry()
    return _registered_path(name)


def subscribe(callback: Callable[[list[str]], None]) -> None:
    """Register *callback* to be invoked (outside the lock) on changes.

    The callback receives the new sorted command list.  It is invoked
    only when the list actually changes vs. the last broadcast, one
    published after this call.
    """
    with _lock:
        _subscribers.append(_Subscription(callback))


def unsubscribe(callback: Callable[[list[str]], None]) -> None:
    """Remove *callback* from the subscriber list (silent if absent).

    Used by :class:`RemoteAccessServer` on shutdown so a fresh server
    instance re-instantiated in the same process does not inherit a
    dead broadcaster bound to the old printer.  A delivery under way
    does not call the callback any more (:func:`_notify`); a call that
    has begun is not waited for.
    """
    with _lock:
        for subscription in _subscribers:
            if subscription.callback == callback:
                subscription.active = False
                _subscribers.remove(subscription)
                break


def _split_slash_command(prompt: str) -> tuple[str, str] | None:
    """Return ``(command, rest)`` when *prompt* starts with ``/xxx``.

    Recognises ``/xxx`` at the very first character of the prompt
    (no leading whitespace, so a stray newline before a slash is not
    treated as a command).  The command name accepts ASCII letters,
    digits, ``_`` and ``-`` — the same characters valid in a
    ``*_sea.py`` filename stem.  Everything after the first
    whitespace run is the sub-task text.

    Args:
        prompt: The raw user prompt.

    Returns:
        ``(command_name, remaining_text)`` when the prompt looks like
        a slash command, else ``None``.  ``remaining_text`` is left
        stripped so ``/xxx   hi`` yields ``("xxx", "hi")``, and is
        ``""`` when the prompt is just ``/xxx``.
    """
    match = _SLASH_RE.match(prompt or "")
    if match is None:
        return None
    return match.group(1), (match.group(2) or "").strip()


_LOADED_STAMP = "_loaded_stamp"
"""Name, in the namespace of a SEA :func:`load_sea` returned, of the script it ran from: the
real path of the file and the revision of the text that ran
(:func:`~kiss.agents.sorcar.sea_settings.source_revision`)."""


def load_sea(sea_path: Path) -> BaseSea:
    """Execute the SEA file at *sea_path* and return an instance of the SEA class it defines.

    The file is executed with
    :func:`kiss.agents.sorcar.sea_settings.execute_python_file`; the SEA class is the
    one subclass of :class:`BaseSea` the file itself defines (an
    imported base class does not count). A native extension keeps the
    classes it imported until the process restarts. The instance's ``path`` is
    *sea_path*; for a guest of the machine it is the script of the
    package that *sea_path* led to when it was checked
    (:func:`guest_sea_refusal`), and that script is what runs: the name
    is not looked up a second time, when a link in a folder of the
    guest's could lead to a script of the guest's own.  The script that
    ran, the file and the revision of its
    text, is kept with the
    instance (``_LOADED_STAMP``): the loader reads the file once, when
    its turn to run it has come, and names the bytes it ran and the
    file it read them from, so what
    :func:`run_picked_hook` runs under a script is the text of that
    script, whatever *sea_path* named (a link moved to another file)
    or held while the load waited for another load of the same script,
    and whatever it names or holds since.

    Args:
        sea_path: Absolute path of the source or compiled SEA module.

    Raises:
        SeaError: When the file cannot be read, compiled or
            executed (whatever it raises), defines no or several
            subclasses of :class:`BaseSea`, its class cannot be
            instantiated without arguments, or the caller is a guest
            of the machine and the script is not one a guest may run
            (:func:`guest_sea_refusal`: nothing is executed).  A Stop landing in the
            import or the instantiation
            (:func:`~kiss.agents.sorcar.sea_settings.is_stop`) is
            re-raised unchanged instead.
    """
    if guest.active():
        script = _guest_script(sea_path)
        if script is None:
            raise SeaError(_not_for_guests(sea_path))
        sea_path = script
    # What a guest's SEA connects to while it is loaded is a public address.
    with guard_proxy.guarded_for_guest():
        return _loaded(sea_path)


_bundled: dict[str, tuple[type[BaseSea], Path, tuple[str, str]]] = {}
"""The class, the script and its stamp (``_LOADED_STAMP``) of each bundled SEA, by its name, as
:func:`load_bundled_sea` first loaded it."""

_bundled_lock = threading.RLock()
"""Held while a bundled SEA is looked up and, the first time, loaded: its script runs once."""


def load_bundled_sea(name: str) -> BaseSea:
    """Return the SEA *name* that the package ships, for a run the daemon itself starts.

    :func:`load_sea` runs what a caller named, so it refuses a guest
    every script but the listed ones.  Here the daemon chose the
    script, by the name of a bundled SEA and never by a path, and what
    the run is asked is the daemon's too (the task-info panel's
    estimate of a task is made by the ``eta`` SEA, for a guest's task
    as for the owner's): nothing a guest names is loaded.

    The script is executed once in the life of the process, by the
    first call for *name* that loads it (a call that arrives meanwhile
    waits for it); that call and every later
    one return a new instance of the class it defined.  A run
    the daemon starts is the daemon's own code, and the daemon is one
    build: an install that replaces the package while a task is in
    flight leaves the daemon on the modules it imported, for as long
    as tasks keep it busy (:mod:`kiss.server.deferred_restart`), and
    the script of the next build, read anew, would call into those
    for what only the next build's modules have.  The script a caller
    names is still read as it is now (:func:`load_sea`).

    Args:
        name: The folder of a bundled SEA (``eta``).

    Raises:
        SeaError: As :func:`load_sea`; also when the package's SEA folder is not on disk.
    """
    with guard_proxy.guarded_for_guest():
        return _instance(*_bundled_class(name))


@locked(_bundled_lock)
def _bundled_class(name: str) -> tuple[type[BaseSea], Path, tuple[str, str]]:
    """Return the class, script and stamp of the bundled SEA *name*, loaded on the first call."""
    loaded = _bundled.get(name)
    if loaded is None:
        folder = _seas_dir()
        if folder is None:
            raise SeaError(f"the bundled SEA {name!r} is not on disk")
        script = sea_script_in(folder / name)
        first = _loaded(script)
        loaded = _bundled[name] = (type(first), script, vars(first)[_LOADED_STAMP])
    return loaded


def _loaded(sea_path: Path) -> BaseSea:
    """Execute the SEA script *sea_path* and return its instance (:func:`load_sea`)."""
    namespace = execute_python_file(str(sea_path))
    # Keyed by identity: a second name for the class (``Main = Sea``) is not a second class.
    classes = list({
        id(value): value for value in namespace.values()
        if isinstance(value, type) and issubclass(value, BaseSea) and value is not BaseSea
        and value.__module__ == namespace["__name__"]
    }.values())
    if len(classes) != 1:
        names = ", ".join(cls.__name__ for cls in classes) or "none"
        raise SeaError(
            f"SEA {str(sea_path)!r} must define exactly one subclass of BaseSea "
            f"(kiss.agents.seas.base.base_sea); found {names}"
        )
    return _instance(classes[0], sea_path, namespace[SOURCE])


def _instance(cls: type[BaseSea], sea_path: Path, script: tuple[str, str]) -> BaseSea:
    """Return a new instance of *cls*, the SEA class that *script* defined, run from *sea_path*."""
    try:
        sea = cls()
    except BaseException as exc:  # noqa: BLE001 — untrusted script code may raise anything
        if is_stop(exc):
            raise
        raise SeaError(
            f"SEA {str(sea_path)!r}: {cls.__name__}() raised: {safe_message(exc)}"
        ) from exc
    sea.path = sea_path
    vars(sea)[_LOADED_STAMP] = script
    return sea


def sea_class(spec: str, relative_to: str | Path = "") -> type[BaseSea]:
    """Return the class of the SEA *spec* names, for a SEA that derives from it.

    ``class MySea(sea_class("bestrouter")): ...`` extends the registered
    command ``bestrouter`` whatever folder it lives in; a *spec* with a
    Python module suffix or a path separator is a file (relative to
    *relative_to*, else the current directory).  A bundled SEA can
    instead be imported (``from kiss.agents.seas.bestrouter.bestrouter_sea
    import BestrouterSea``).

    Args:
        spec: A registered command name or a path.
        relative_to: The directory a relative path is resolved against
            (pass ``__file__``'s folder).

    Raises:
        SeaError: When *spec* is no registered command or existing
            Python module, or the file is broken (:func:`load_sea`).
    """
    if is_sea_path(spec):
        path = Path(expand_user(spec))
        if not path.is_absolute() and relative_to:
            path = Path(relative_to) / path
        _note_picker_base(path)
        if not is_sea_filename(path) or not path.is_file():
            raise SeaError(
                f"sea_class({spec!r}): not an existing Python (.py) file or compiled module"
            )
    else:
        found = get_command(spec)
        _note_picker_base(spec, found)
        if found is None:
            raise SeaError(
                f"sea_class({spec!r}): not a registered SEA command; "
                f"known commands: {', '.join(list_commands()) or 'none'}"
            )
        path = found
        _note_picker_base(path)
    return type(load_sea(path.resolve()))


def _note_picker_base(base: Path | str, resolved: Path | None = None) -> None:
    """Record what the SEA the model picker is loading on this thread, if any, read of its
    base *base*: a file's stamp as it is now, before the file runs, or the script
    *resolved* a command name resolved to."""
    bases = getattr(_picker_load, "bases", None)
    if bases is None:
        return
    if isinstance(base, Path):
        base = base.resolve()
        bases[base] = _reading(base)
    else:
        bases[base] = resolved


def _reading(base: _Watched) -> _Reading:
    """Return what the verdict cache watches of *base* now: a file's revision stamp, the
    script the command name resolves to (``None`` when it is not registered), or whether
    the module ``sys.modules`` holds under ``base[0]`` binds the name ``base[1]``.

    A file that cannot be read is ``None`` whatever its stamp: a
    ``chmod`` that makes it readable changes no stamp, and the load
    that failed on it is to run again.  A file costs an ``access`` and
    a ``stat``, never a parse
    (:func:`~kiss.agents.sorcar.sea_settings.parsed_sea`, whose memo
    would also keep answering for a file that has become unreadable):
    a failed load watches every library module it imported.
    """
    if isinstance(base, Path):
        return file_stamp(base) if os.access(base, os.R_OK) else None
    if isinstance(base, tuple):
        return base[1] in getattr(sys.modules.get(base[0]), "__dict__", ())
    return _registered_path(base)


def sea_layers(
    sea_path: Path, base: Path | None = None, loaded: Iterable[BaseSea] = (),
) -> list[BaseSea]:
    """Load the SEA at *sea_path*, under the model-picker SEA *base* when there is one.

    Args:
        sea_path: Absolute path of the source or compiled SEA module.
        base: Path of a SEA whose methods apply before *sea_path*'s
            (the model-picker SEA of the tab a run was submitted from),
            or ``None``.
        loaded: SEAs already loaded: one whose :attr:`BaseSea.path` is
            a layer's file is reused instead of executing it again.

    Returns:
        The loaded SEAs, *base* first; one entry when *base* is
        ``None`` or the same file.

    Raises:
        SeaError: When a file is broken (:func:`load_sea`).  Malformed
            settings fail in :func:`evaluate_sea`, which every caller
            runs next.
    """
    by_path = {sea.path: sea for sea in loaded}
    seas = [by_path.get(sea_path) or load_sea(sea_path)]
    if base is not None and base != sea_path:
        seas.insert(0, by_path.get(base) or load_sea(base))
    return seas


def _chain(
    seas: list[BaseSea], name: str, include_base: bool = True
) -> list[Callable[..., Any]]:
    """Return the bound *name* methods of *seas*, each SEA's classes base first.

    The launcher's chaining (``base_prompt`` etc.): every class of a
    SEA's inheritance chain that defines *name* itself contributes,
    base class first, so a SEA's method runs on top of its base's
    without calling ``super()``.  :class:`BaseSea` itself is the root
    of every chain, so its method runs first on every run and editing
    ``base_sea.py`` customizes every run; *include_base* ``False``
    leaves it out (:func:`defines`, which asks what a SEA adds).
    """
    methods = []
    seen: set[tuple[str, str]] = set()
    for sea in seas:
        for cls in reversed(type(sea).__mro__):
            # A class both SEAs share (the picker's, when the run's SEA
            # derives from it) contributes once, in the picker's place.
            # Keyed by source file, not module name: the same class is
            # one module when imported and another when its file is
            # executed by ``load_sea``.  By the file itself, not the
            # spelling of its path: imported through a ``sys.path``
            # entry that is a symlink, it is the file the registry
            # names by its resolved path.
            file = _file_of(cls)
            key = (_real_path(file) if file else cls.__module__, cls.__qualname__)
            if cls is BaseSea and not include_base:
                continue
            if name in vars(cls) and key not in seen:
                seen.add(key)
                methods.append(_bound(sea, cls, name))
    return methods


def sea_name(seas: list[BaseSea]) -> str:
    """Return the display name of the SEA a run of *seas* is reported under.

    The outermost SEA's :func:`~kiss.agents.sorcar.sea_settings.script_name`;
    ``""`` for a run of the bare :class:`BaseSea` (a plain run names no
    SEA even though it goes through ``base_sea.py``).
    """
    if type(seas[-1]) is BaseSea:
        return ""
    return script_name(str(seas[-1].path))


def _real_path(file: Path) -> str:
    """Return the path of *file* with its symlinks resolved; as it is spelt when it is no path
    a file can have (an embedded NUL: a script may leave anything in its ``__file__``)."""
    try:
        return os.path.realpath(file)
    except ValueError:
        return str(file)


def _file_of(obj: Any) -> Path | None:
    """Return the source file of the module a class or function was defined in, if known."""
    module = sys.modules.get(getattr(obj, "__module__", ""))
    file = getattr(module, "__file__", None)
    return Path(file) if file else None


def _bound(sea: BaseSea, cls: type, name: str) -> Callable[..., Any]:
    """Return the method *name* of *cls* bound to *sea*; a non-function attribute is an error.

    A native method can be a C descriptor owned by the class or a
    function-like descriptor (e.g. Cython). Bind them as Python methods
    so hooks have both ``__self__`` and ``__func__``. A callable alone
    (``staticmethod``, ``len``, a class) is still not an instance method.
    """
    attr = vars(cls)[name]
    if (
        inspect.isfunction(attr)
        or isinstance(attr, MethodDescriptorType) and attr.__objclass__ is cls
        or (inspect.ismethoddescriptor(attr) and callable(attr)
            and hasattr(attr, "__code__") and hasattr(attr, "__name__"))
    ):
        return MethodType(attr, sea)
    raise SeaError(
        f"{name} of SEA {str(sea.path)!r} must be a method, got {type(attr).__name__}"
    )


def _method(sea: BaseSea, name: str) -> Callable[..., Any]:
    """Return the bound method *name* of *sea* (its own or a base's), checked by :func:`_bound`."""
    for cls in type(sea).__mro__:
        if name in vars(cls):
            return _bound(sea, cls, name)
    raise AttributeError(name)  # unreachable: BaseSea defines every contract method


def defines(seas: list[BaseSea], name: str) -> bool:
    """Return whether a class of *seas* other than :class:`BaseSea` defines the method *name*.

    What ``/xxx check`` and the linter report as the SEA's own
    contribution; the launcher applies the chain whether or not a SEA
    adds to the base's method.
    """
    return bool(_chain(seas, name, include_base=False))


def _label(method: Callable[..., Any]) -> str:
    """Return ``name() of SEA '<path>'`` for a bound SEA method, for diagnostics."""
    sea = method.__self__  # type: ignore[attr-defined]
    return f"{method.__name__}() of SEA {str(sea.path)!r}"


def _call(method: Callable[..., Any], *args: Any, log: bool = True) -> Any:
    """Call a bound SEA method; whatever it raises becomes a :exc:`SeaError`.

    Except a Stop (:func:`~kiss.agents.sorcar.sea_settings.is_stop`),
    re-raised unchanged: the method did not fail, the task was stopped,
    so nothing (the model picker's verdict cache included) records it
    as broken.  The failure is logged with its traceback unless *log* is
    ``False`` (a probe whose failure is an ordinary outcome,
    :func:`own_settings` and :func:`inherited_settings`).  Of a SEA that
    runs for a guest of the machine the log gets the method and the kind
    of the error alone (:func:`kiss.core.user_context.log_failure`): the
    text of an error and its traceback can quote what the method read of
    the guest's, and the log is the machine's.
    """
    try:
        return method(*args)
    except BaseException as exc:  # noqa: BLE001 — untrusted script code may raise anything
        if is_stop(exc):
            raise
        if log:
            user_context.log_failure(logger, "%s raised", _label(method))
        raise SeaError(f"{_label(method)} raised: {safe_message(exc)}") from exc


def _fold_methods[T](
    methods: list[Callable[..., Any]], value: T, check: Callable[[str, Any], T]
) -> T:
    """Thread *value* through *methods* in order, checking each result with *check*."""
    for method in methods:
        value = check(_label(method), _call(method, value))
    return value


def declared_settings(seas: list[BaseSea]) -> dict[str, Any]:
    """Return the settings *seas* declare: every ``settings`` method folded over ``{}``, base first.

    What a SEA writes before its base class's defaults are laid under it.  A
    ``work_dir`` is kept as written: the launcher anchors a relative one
    at the calling task's directory
    (:func:`kiss.agents.sorcar.sea_settings.anchored_work_dir`), as it
    does a call's ``work_dir`` option.  The record each layer returns is
    checked as :func:`~kiss.agents.sorcar.sea_settings.resolve_settings`
    checks the final one (known keys, every value of its key's type), so
    an ill-typed write is refused whatever a later layer writes over it:
    the verdict on a chain does not depend on the order of its layers.

    Raises:
        SeaError: When a ``settings`` method raises, returns no dict, or
            returns a record with an unknown key or an ill-typed value
            (the error names the SEA and the method that wrote it).
    """
    record: dict[str, Any] = {}
    for method in _chain(seas, "settings"):
        record = _check_dict(_label(method), _call(method, record))
        try:
            resolve_settings(record)
        except SeaError as exc:
            path = method.__self__.path  # type: ignore[attr-defined]
            raise SeaError(f"SEA {str(path)!r}: {exc} (in {method.__qualname__})") from exc
    return record


def own_settings(sea: BaseSea) -> dict[str, Any]:
    """Return what the SEA's own class (not its bases) writes in ``settings``, over ``{}``.

    A tooling probe (the linter's ``redundant-key`` comparison, the
    docs).  A ``settings`` that reads what its bases lay
    (``settings["x"]``) cannot run over ``{}``: it raises
    :exc:`SeaError` like any failing method, but nothing is logged,
    since a run folds the bases first and the script is not broken.
    """
    if "settings" not in vars(type(sea)):
        return {}
    method = _bound(sea, type(sea), "settings")
    return _check_dict(_label(method), _call(method, {}, log=False))


def inherited_settings(sea: BaseSea) -> dict[str, Any]:
    """Return what the SEA's base classes write in ``settings``, over ``{}``, base first.

    The values a key of :func:`own_settings` repeats when it equals one
    of these (the linter's ``redundant-key`` finding).  A tooling probe
    like it: a method that cannot run again on the instance raises
    :exc:`SeaError`, unlogged.
    """
    methods = _chain([sea], "settings")
    if "settings" in vars(type(sea)):
        methods.pop()  # the chain ends with the SEA's own class
    record: dict[str, Any] = {}
    for method in methods:
        record = _check_dict(_label(method), _call(method, record, log=False))
    return record


def is_channel(seas: list[BaseSea]) -> bool:
    """Return whether the run of *seas* is a channel (a SEA derives from ``ChannelSea``)."""
    return any(isinstance(sea, ChannelSea) for sea in seas)


def base_settings(seas: list[BaseSea]) -> dict[str, Any]:
    """Return the effective settings of *seas*: the declared ones resolved.

    :func:`declared_settings` through
    :func:`kiss.agents.sorcar.sea_settings.resolve_settings` (the
    channel locks for a :func:`is_channel` run; the type checks passed
    on every layer in :func:`declared_settings` already).

    Raises:
        SeaError: When a ``settings`` method raises or returns no
            dict, or the settings are malformed (naming the SEA and
            the method that wrote them).
    """
    return resolve_settings(declared_settings(seas), is_channel(seas))


def sea_settings(sea_path: Path) -> dict[str, Any]:
    """Return the effective settings of the SEA at *sea_path* (:func:`base_settings`).

    For a caller that holds only the path (a SEA reading another
    SEA's settings); the daemon's own run path loads the
    layers once (``sea_apply.load_layers``) and evaluates them with
    :func:`evaluate_sea`.

    Raises:
        SeaError: When the file is broken or its settings are
            malformed, so the caller fails with the diagnostic instead
            of running against a broken SEA.
    """
    return base_settings([load_sea(sea_path)])


def base_prompt(seas: list[BaseSea], task: str, task_id: str = "") -> str:
    """Return *task* after every ``prompt`` method of *seas*, base first, ``{task_id}`` filled in.

    Every ``{task_id}`` of the final text — written by a method or by
    the caller's own task text — is replaced by *task_id* (the calling
    task's id, or ``""`` when there is none).

    Raises:
        SeaError: When a ``prompt`` method raises or returns
            anything but a string, or changes the text to one that is
            empty once ``{task_id}`` is filled in (a method that returns
            its argument unchanged, the stock :class:`BaseSea`, may pass
            an empty task through).
    """
    for method in _chain(seas, "prompt"):
        result = _check_text(_label(method), _call(method, task))
        if result != task and not result.replace("{task_id}", task_id).strip():
            raise SeaError(f"{_label(method)} must return a non-empty string")
        task = result
    return task.replace("{task_id}", task_id)


def _fold_system_prompt(methods: list[Callable[..., Any]], system_prompt: str) -> str:
    """Thread *system_prompt* through the ``system_prompt`` *methods* in order."""
    return _fold_methods(methods, system_prompt, _check_text)


def _fold_tools(
    methods: list[Callable[..., Any]], tools: list[Callable[..., Any]]
) -> list[Callable[..., Any]]:
    """Thread a copy of *tools* through the ``tools`` *methods* in order."""
    return _fold_methods(methods, list(tools), _check_tools)


_DISABLED_HOOKS = "_disabled_hooks"
"""Name, in the namespace of a SEA instance, of the set of its optional hooks (hook name and
function, as a class of its MRO defines it) that failed in the run under way: :func:`_hook`
calls none of them again in that run, and the next run's toolset starts without the set
(:func:`_run_tools`)."""


def _run_tools(
    seas: list[BaseSea], methods: list[Callable[..., Any]], tools: list[Callable[..., Any]]
) -> list[Callable[..., Any]]:
    """Return the toolset of a run of *seas*: *tools* folded through their ``tools`` *methods*.

    A run builds its toolset once, when it starts, and the daemon runs
    every ``<task>`` block and queued follow-up of a prompt on the
    hooks of one :class:`SeaRun`.  So a run of *seas* starts here: an
    optional hook the run before disabled (:func:`_hook`) is asked
    again in this one.
    """
    for sea in seas:
        vars(sea).pop(_DISABLED_HOOKS, None)
    return _fold_tools(methods, tools)


def _optional_hooks(sea: BaseSea, cls: type) -> tuple[str, ...]:
    """Return the ``optional_hooks`` *cls* itself declares; anything but names is an error.

    A tuple (or list) of plain strings.  Anything else, such as a
    typo'd ``optional_hooks = None``, raises :exc:`SeaError` naming the
    SEA instead of a bare ``TypeError`` from the membership test of
    :func:`_optional`.
    """
    declared = vars(cls).get("optional_hooks", ())
    if type(declared) in (tuple, list):
        bad = [name for name in declared if type(name) is not str]
    else:
        bad = [declared]
    if bad:
        raise SeaError(
            f"optional_hooks of SEA {str(sea.path)!r} must be a tuple of hook names, "
            f"got {type(bad[0]).__name__}"
        )
    return tuple(declared)


def _optional(method: Callable[..., Any], hook: str) -> bool:
    """Whether every class that defines *method* as its *hook* calls *hook* optional.

    The hook is named by the chain that calls it, not by the function's
    own name, so a function bound under another hook's name is judged
    as the hook it serves.  A bound method does not say which class of
    the chain it came from, so a function two classes bind as the same
    hook is optional only when both say so: a guard is never passed
    over because another class reuses its function.
    """
    sea, function = method.__self__, method.__func__  # type: ignore[attr-defined]
    owners = [cls for cls in type(sea).__mro__ if vars(cls).get(hook) is function]
    return bool(owners) and all(hook in _optional_hooks(sea, cls) for cls in owners)


def _hook[T](
    hook: str, method: Callable[..., Any], check: Callable[[str, Any], T], *args: Any
) -> T | None:
    """Return the checked result of *method*, the SEA's *hook*, ``None`` for one to skip.

    A hook that raises, or returns what *check* refuses, is a defect of
    the SEA, never of the model.  What follows depends on what the
    class that defines the hook says of it (``BaseSea.optional_hooks``):

    * A hook listed there adds to the run and guards nothing.  Its
      failure is logged once with its traceback (for a guest of the
      machine with the hook and the kind of the error alone, as
      :func:`_call` logs), the
      hook is disabled for the rest of the run (:data:`_DISABLED_HOOKS`:
      the instance is the run's) and ``None`` is returned: the caller
      goes on as if the SEA had no such hook.  Nothing reaches the
      agent, which would tell the model that its request had failed,
      ask it again and end the task at the third failure in a row.
    * Any other hook may be a guard, for all the launcher knows, and a
      guard that cannot answer must not be passed over: the
      :exc:`SeaError` is raised as it always was, so the tool call the
      hook was asked about does not run and the model request it was
      to pass is not made, and three such failures in a row end the
      task.  A hook is never disabled unless its class asked for it:
      a model cannot switch a guard off with arguments that make it
      raise.
    """
    sea, function = method.__self__, method.__func__  # type: ignore[attr-defined]
    disabled: set[tuple[str, Any]] = vars(sea).setdefault(_DISABLED_HOOKS, set())
    if (hook, function) in disabled:
        return None
    optional = _optional(method, hook)
    try:
        return check(_label(method), _call(method, *args, log=not optional))
    except SeaError as exc:
        if not optional:
            raise
        disabled.add((hook, function))
        user_context.log_failure(
            logger, "%s: an optional hook, disabled for the rest of the run",
            exc if user_context.current() is None else f"{_label(method)} raised",
        )
        return None


def _fold_llm_call_hook(methods: list[Callable[..., Any]], new_messages: list[Any]) -> list[Any]:
    """Thread *new_messages* through the ``llm_call_hook`` *methods* in order.

    An optional hook that failed is passed over (:func:`_hook`): the
    messages go on as the hooks before it left them.
    """
    for method in methods:
        result = _hook("llm_call_hook", method, _check_list, new_messages)
        if result is not None:
            new_messages = result
    return new_messages


def _first_refusal(
    methods: list[Callable[..., Any]], name: str, args: dict[str, Any]
) -> Verdict:
    """Return the first refusing verdict of the ``tool_call_hook`` *methods*, else the allowance.

    The allowance carries the notes of the allowing verdicts
    (:func:`~kiss.core.tool_verdict.allow_with_note`), in chain order;
    it is ``ALLOW`` itself when none carries one.  An optional hook
    that failed has no say (:func:`_hook`); the failure of any other
    is raised, and the call does not run.
    """
    notes = ""
    for method in methods:
        verdict = _hook("tool_call_hook", method, _check_verdict, name, args)
        if verdict is None:
            continue
        if not verdict.allowed:
            return verdict
        notes += verdict.text
    return Verdict(True, notes) if notes else ALLOW


def _first_run_end(methods: list[Callable[..., Any]], reply: LLMReply) -> Verdict:
    """Return the first ``end_run`` verdict of the ``llm_response_hook`` *methods*, else ``ALLOW``.

    Raises:
        SeaError: When a method returns a verdict that neither allows
            nor ends the run (a ``refuse(text)``: a reply cannot be
            refused, only acted on or made the run's end).
    """
    for method in methods:
        verdict = _hook("llm_response_hook", method, _check_verdict, reply)
        if verdict is not None and not verdict.allowed:
            if not verdict.ends_run:
                raise SeaError(
                    f"{_label(method)} must return ALLOW or end_run(result), "
                    f"got refuse({verdict.text!r})"
                )
            return verdict
    return ALLOW


def base_system_prompt(seas: list[BaseSea], system_prompt: str) -> str:
    """Return *system_prompt* after every ``system_prompt`` method of *seas*, base first.

    Like :func:`base_prompt`: each method receives the text so far and
    what it returns is the text, whether it appended to it or replaced
    it.  The run uses the last return verbatim.

    Raises:
        SeaError: When a ``system_prompt`` method raises or
            returns anything but a string.
    """
    return _fold_system_prompt(_chain(seas, "system_prompt"), system_prompt)


def base_tools(seas: list[BaseSea], tools: list[Callable[..., Any]]) -> list[Callable[..., Any]]:
    """Return *tools* after every ``tools`` method of *seas*, base first (a copy is passed)."""
    return _fold_tools(_chain(seas, "tools"), tools)


def base_tool_call_hook(seas: list[BaseSea], name: str, args: dict[str, Any]) -> Verdict:
    """Return the first refusing verdict a ``tool_call_hook`` of *seas* gives, else ``ALLOW``.

    Every hook returns a :class:`~kiss.core.tool_verdict.Verdict`
    (``ALLOW`` or ``refuse(text)``); anything else — ``None``, a
    string — is a broken SEA (``uv run sea lint`` flags such returns as
    ``verdict``).
    """
    return _first_refusal(_chain(seas, "tool_call_hook"), name, args)


def base_llm_call_hook(seas: list[BaseSea], new_messages: list[Any]) -> list[Any]:
    """Return *new_messages* after every ``llm_call_hook`` method of *seas*, base first."""
    return _fold_llm_call_hook(_chain(seas, "llm_call_hook"), new_messages)


def base_llm_response_hook(seas: list[BaseSea], reply: LLMReply) -> Verdict:
    """Return the first ``end_run`` an ``llm_response_hook`` of *seas* returns, else ``ALLOW``."""
    return _first_run_end(_chain(seas, "llm_response_hook"), reply)


@dataclass
class SeaRun:
    """What a run takes from its SEAs (:func:`evaluate_sea`).

    Attributes:
        task: The task text the run was submitted with.
        settings: The effective settings (:func:`base_settings`).
        prompt: ``task`` after every ``prompt`` method,
            ``{task_id}`` replaced by the calling task's id.
        system_prompt_hook: ``system_prompt -> system_prompt``
            (:func:`base_system_prompt`).
        tools_hook: ``tools -> tools`` (:func:`base_tools`).
        llm_call_hook: ``new_messages -> messages``
            (:func:`base_llm_call_hook`).
        tool_call_hook: ``(name, args) -> verdict``
            (:func:`base_tool_call_hook`).
        llm_response_hook: ``reply -> verdict``
            (:func:`base_llm_response_hook`).
    """

    task: str
    settings: dict[str, Any]
    prompt: str
    system_prompt_hook: Callable[[str], str]
    tools_hook: Callable[[list[Any]], list[Any]]
    llm_call_hook: Callable[[list[Any]], list[Any]]
    tool_call_hook: Callable[[str, dict[str, Any]], Verdict]
    llm_response_hook: Callable[[LLMReply], Verdict]


def evaluate_sea(seas: list[BaseSea], task: str, task_id: str = "") -> SeaRun:
    """Return the configuration of a run of *seas* on *task*.

    The settings and the prompt are computed now; the system prompt,
    tools and the three hooks are returned as callables for the run to
    apply where it assembles its system prompt, builds its toolset, and
    makes its LLM and tool calls.  Every chain starts at
    :class:`BaseSea`, so the callables are always present (identities
    unless ``base_sea.py`` or a SEA changes something).

    Args:
        seas: The loaded SEAs (:func:`sea_layers`), or ``[BaseSea()]``
            for a run that names no SEA.
        task: The task text the run was submitted with.
        task_id: The calling task's id, substituted for ``{task_id}``
            in the prompt (empty when there is none).

    Raises:
        SeaError: When a ``settings`` or ``prompt`` method raises
            or returns a value of the wrong type, a hook attribute is
            not a method, or an ``optional_hooks`` is not a tuple of
            hook names.
    """
    # The chains are built once: a non-method attribute fails now, not at
    # the hook's first call, and the hooks run over the bound methods.
    for sea in seas:  # a broken optional_hooks fails now too, not at the first hook call
        for cls in type(sea).__mro__:
            _optional_hooks(sea, cls)
    chains = {
        name: _chain(seas, name)
        for name in (
            "system_prompt", "tools", "llm_call_hook", "tool_call_hook", "llm_response_hook",
        )
    }
    return SeaRun(
        task,
        base_settings(seas),
        base_prompt(seas, task, task_id),
        functools.partial(_fold_system_prompt, chains["system_prompt"]),
        functools.partial(_run_tools, seas, chains["tools"]),
        functools.partial(_fold_llm_call_hook, chains["llm_call_hook"]),
        functools.partial(_first_refusal, chains["tool_call_hook"]),
        functools.partial(_first_run_end, chains["llm_response_hook"]),
    )


def _reject(label: str, value: Any, expected: str) -> SeaError:
    """Return the :exc:`SeaError` for a method result *value* that is not *expected*.

    An ``async def`` method returns a coroutine: it is closed here, so
    the GC does not add ``RuntimeWarning: coroutine ... was never
    awaited`` on stderr to the error the caller gets.
    """
    if inspect.iscoroutine(value):
        value.close()
    return SeaError(f"{label} must return {expected}, got {type(value).__name__}")


def _check_verdict(label: str, value: Any) -> Verdict:
    """Return *value* as a :class:`Verdict`, or raise :exc:`SeaError`."""
    if not isinstance(value, Verdict):
        raise _reject(
            label, value,
            "a Verdict (ALLOW, or refuse(text), from kiss.agents.seas.base.base_sea)",
        )
    return value


def _check_text(label: str, value: Any) -> str:
    """Return *value* as a plain string, or raise :exc:`SeaError`.

    A ``str`` subclass from an untrusted script is copied into an exact
    ``str`` (its own methods may raise), so later ``strip()``/joins
    cannot run script code.  ``str()`` alone is no copy: it returns
    whatever the subclass's ``__str__`` does, the instance itself
    included, so ``str.__str__`` copies its result.
    """
    if not isinstance(value, str):
        raise _reject(label, value, "a string")
    try:
        return str.__str__(str(value))
    except BaseException as exc:  # noqa: BLE001 — an untrusted str subclass may raise
        if is_stop(exc):
            raise
        raise SeaError(f"{label} returned a broken value: {safe_message(exc)}") from exc


def _check_dict(label: str, value: Any) -> dict[str, Any]:
    """Return *value* as a dict, or raise :exc:`SeaError`."""
    if not isinstance(value, dict):
        raise _reject(label, value, "a dict")
    return value


def _check_list(label: str, value: Any) -> list[Any]:
    """Return *value* as a list, or raise :exc:`SeaError`."""
    if not isinstance(value, list):
        raise _reject(label, value, "a list")
    return value


def _check_tools(label: str, value: Any) -> list[Callable[..., Any]]:
    """Return *value* as a list of tool callables, or raise :exc:`SeaError`.

    A run registers a tool under its ``__name__``, the name the model calls it by.  A
    callable that has none (a ``functools.partial``, an instance with ``__call__``) is
    refused here, in words that name the SEA: ``/check`` and the run get the same error.
    """
    nameless: list[str] | None = None
    try:
        if isinstance(value, list) and all(callable(tool) for tool in value):
            nameless = [type(tool).__name__ for tool in value if not _tool_name(tool)]
            if not nameless:
                return value
    except BaseException as exc:  # noqa: BLE001 — an untrusted list may raise while iterated
        if is_stop(exc):
            raise
        raise SeaError(f"{label} returned a broken list: {safe_message(exc)}") from exc
    if nameless is None:
        raise _reject(label, value, "a list of tool callables (not a file path)")
    raise SeaError(
        f"{label} returned a tool that has no __name__ (a {nameless[0]}); "
        "a run registers a tool under it: wrap it in a named function"
    )


PICKED_HOOK_TIMEOUT_SECONDS = 15.0
"""How long :func:`run_picked_hook` waits for ``on_picked_as_model()`` before moving on."""

_Script = tuple[str, str | None]
"""A script: the real path of the file and the revision of its text.  The file counts beside
the text: a SEA reads its ``self.path`` and the files next to it, so two files of one text
are two scripts, while one file is one script however its path is spelt."""

_PickedHook = tuple[str, str, _Script | None]
"""A picked hook: the model name, the work directory and the script the SEA ran from
(``_LOADED_STAMP``; ``None`` for a SEA :func:`load_sea` did not load)."""

_picked_hooks: dict[_PickedHook, threading.Thread] = {}
"""The thread each picked hook is reserved for, until the hook is over (:func:`run_picked_hook`).

Guarded by ``_lock``.  A thread is entered before it is started and runs the hook only
while the entry is its own; an entry whose thread is not alive counts for nothing."""


def _log_picked_hook(hook: _PickedHook, sea: BaseSea | None) -> None:
    """Run ``on_picked_as_model(work_dir)`` of *sea*, else of the SEA the model names; log it.

    The body of the thread *hook* is reserved for, so a ``sea`` of
    ``None`` costs the caller no script load; a given ``sea`` runs as
    it was loaded, whether or not the registry still lists it when the
    thread gets to it.  A thread whose entry is no longer its own (a
    later pick replaced it before it got going) runs nothing.  The
    thread gives up its entry once the hook is over.  A script that
    loaded as another than the one its pick was keyed by (edited, or
    registered anew from another file, in between) is picked again as
    it loaded: its hook runs under the script that was executed, where
    the next pick finds it, and whoever waits for this thread waits
    for that run.
    """
    model, work_dir, script = hook
    try:
        if locked_call(_lock, _picked_hooks.get, hook) is not threading.current_thread():
            return
        if sea is None:
            sea_path = model_sea(model)
            if sea_path is None:
                return
            sea = load_sea(sea_path)
        if vars(sea).get(_LOADED_STAMP) == script:
            note = _call(_method(sea, "on_picked_as_model"), work_dir)
            if note:
                logger.info("SEA %s picked as model: %s", model, note)
            return
    except SeaError:
        logger.warning("SEA %s: on_picked_as_model() failed", model, exc_info=True)
        return
    finally:
        locked_call(_lock, _end_picked_hook, hook)
    run_picked_hook(model, work_dir, sea=sea)


def _end_picked_hook(hook: _PickedHook) -> None:
    """Remove the entry of *hook* if it is this thread's; the caller holds ``_lock``."""
    if _picked_hooks.get(hook) is threading.current_thread():
        del _picked_hooks[hook]


def _picked_hook_thread(hook: _PickedHook, sea: BaseSea | None) -> threading.Thread:
    """Return the thread *hook* is reserved for: the one running it, else a new one, started.

    The caller holds ``_lock``.  The thread is entered before it is
    started: a Stop landing in ``Thread.start()``, which waits for the
    new thread to get going, would otherwise leave a running hook that
    no pick finds, and every pick would start another.  The thread
    needs ``_lock`` to see that the entry is its own, so it runs
    nothing before its pick has left here.  A start that is refused
    takes its entry back.  The runner's injected Stop waits for the
    start to end (``call_without_injection``): raised where
    ``Thread.start()`` had taken the lock of the thread's ``_started``
    event, it left the thread blocked on that lock for good, never
    run.  A start that a Ctrl-C cuts (the main thread's own, which
    nothing holds back) leaves its entry, because nothing tells
    whether the thread exists: a thread that does not is not alive,
    so no pick shares it and the next one replaces it, as it replaces
    one that has yet to get going, which then finds the entry is not
    its own.

    Raises:
        RuntimeError: The process is out of threads.
    """
    thread = _picked_hooks.get(hook)
    if thread is None or not thread.is_alive():
        thread = threading.Thread(
            target=_log_picked_hook, args=(hook, sea), name="sea-picked-hook", daemon=True
        )
        _picked_hooks[hook] = thread
        try:
            call_without_injection(thread.start)
        except RuntimeError:
            del _picked_hooks[hook]
            raise
    return thread


def run_picked_hook(
    model: str,
    work_dir: str,
    wait: bool = True,
    sea: BaseSea | None = None,
) -> None:
    """Run the picked SEA's ``on_picked_as_model(work_dir)`` hook on a thread.

    The hook is a model-picker SEA's chance to act on being chosen as a
    tab's model — a router can make sure that a scheduled job it relies on
    exists.  The daemon calls it when the user picks the SEA
    (``selectModel``) and once per run whose model is the SEA.  A pick
    whose hook is still running from an earlier pick of the same model,
    directory and script (the file and the revision of its text, as
    its load recorded them) shares that run instead of starting another, so a hook
    that never returns holds one thread, not one per pick.  The
    revision is that of the text the SEA ran from (a digest
    of the bytes its load executed), not the one the file has when it
    is picked: the hook of a script fixed since runs beside the stuck
    hook of its old text, whichever was loaded or picked first, and a
    script saved again unchanged is the same hook.  The text is the
    picked script's own: a fix in a file its class derives from is no
    new revision of it.  A command registered anew from another file
    is another script, though its text be the same: its hook runs
    beside the stuck one of the first file.  Hooks of picks from different directories may
    overlap: a hook that must not race gets its atomicity from what it
    calls (``cron_job("ensure")`` for a hook that schedules a job).  Whatever the hook
    returns is logged; a hook that raises is logged and never fails the
    caller, one that blocks is abandoned on its daemon thread after
    :data:`PICKED_HOOK_TIMEOUT_SECONDS`, and a thread that cannot start
    is logged too, because the task the user typed does not depend on
    it.

    Args:
        model: The picked model name, a SEA command name
            (:func:`model_sea` maps it to the file; a real model name
            runs nothing, and one that is no command starts no thread).
        work_dir: The tab's or run's work directory, passed to the hook.
        wait: Block up to :data:`PICKED_HOOK_TIMEOUT_SECONDS` for the hook,
            the shared run included (a run wants its side effects in
            place before it starts); ``False`` returns at once (the
            picker handler must not stall the daemon's command loop).
        sea: The already-loaded SEA (a run loads the file once and
            shares it; its hook runs even when the registry drops the
            entry meanwhile); ``None`` resolves *model* through
            :func:`model_sea` and loads the file, on the hook thread.
            Only the registry (filled first when it is still empty, as
            :func:`model_sea` fills it) and the bytes of the registered
            script are read here, for the revision its text has now.
            The script is named as a load names it: resolved once, its
            text read from the file it resolved to.
    """
    if sea is None:
        list_commands()  # populate the registry on a cold start
        path = _registered_path(model)
        if path is None:
            return
        real_path = os.path.realpath(path)
        script: _Script | None = (real_path, file_revision(Path(real_path)))
    else:
        script = vars(sea).get(_LOADED_STAMP)
    try:
        thread = locked_call(_lock, _picked_hook_thread, (model, work_dir, script), sea)
    except RuntimeError:  # the process is out of threads
        logger.warning("SEA %s: on_picked_as_model() not run", model, exc_info=True)
        return
    if not wait:
        return
    # Sliced so the daemon's forced Stop (an async exception injected into
    # the task thread) lands between slices instead of after the whole wait.
    deadline = time.monotonic() + PICKED_HOOK_TIMEOUT_SECONDS
    while thread.is_alive() and time.monotonic() < deadline:
        thread.join(0.2)
    if thread.is_alive():
        logger.warning(
            "SEA %s: on_picked_as_model() still running after %.0f s; going on without it",
            model, PICKED_HOOK_TIMEOUT_SECONDS,
        )


def _registers_as_model(
    sea_path: Path, reads: list[dict[_Watched, _Reading]] | None = None
) -> bool:
    """Return whether the SEA at *sea_path* defines ``register_as_model()`` returning ``True``.

    *reads*, when given, receives the maps the call records what it
    reads in, as it fills them: what :meth:`_ModelCheck.outdated`
    compares while the call is still running.

    A script that whoever is current may not run (a guest of the
    machine, a script off the guests' list: :func:`guest_sea_refusal`)
    is no model-picker entry for them.  Nothing of it is read or
    executed, and the verdict kept below is neither read nor written:
    it is about the script, the same for everybody who may run it, so
    a guest's refusal kept there would take the entry from the owner's
    picker, and the owner's verdict would offer a guest a model the
    guest cannot run.

    The verdict is cached per file stamp (the revision
    :func:`~kiss.agents.sorcar.sea_settings.parsed_sea` read, so both
    an edit and an atomic replacement are re-read) of the script and
    of every file its class derives from, since the method may be
    inherited from a custom base (``class X(sea_class(...))``) and an
    edit of that base alone changes the verdict; a base is stamped as
    it was before it ran, so one edited while the load was in flight
    is re-read too, a base named by command is also keyed on the
    script the name resolves to (:func:`_reading`), and a base the
    script imports the ordinary way is re-executed once it changed
    (:func:`~kiss.agents.sorcar.sea_settings.refresh_imported_module`),
    with every class deriving from it (:func:`_refresh_bases`), so the
    stamp describes the class the script derives from. Skip a source
    file if it neither mentions ``register_as_model`` nor derives from
    a custom base that could supply the method; bytecode installed with
    what its source declared
    (:func:`~kiss.agents.sorcar.sea_settings.write_declarations`) is
    decided the same way. Any other binary has no such source
    information, so the picker asks the loaded class directly.
    A script that cannot be read, fails to
    import or whose method raises is logged and treated as not
    registered, so one broken SEA cannot break the model picker.  A
    load that missed a name of a module because the module, or its
    submodule of that name, was still being imported (``from module
    import name`` or ``module.name``, in the script or in a base
    :func:`sea_class` loads for it; ``import`` hands a module over
    half-initialised when its thread waits for a module this thread
    imports) is not cached, whether that import is still under way,
    has bound the name since or (``from module import name``, the
    statement's own failure, :func:`_import_raised`) has failed since,
    the module gone from ``sys.modules`` and its source no part of
    what this thread ran (:func:`_ran_source_of`; a module this thread
    was importing itself is the file's failure): the next lookup
    loads again.  Nor is a failed load that looked for a module
    no finder found (:class:`_PickerImports`): no file
    names such a module, so nothing would re-read the verdict once it
    is created or installed.  A name missed in a module imported
    before the load is watched itself: the verdict is re-read once
    that module binds it.
    """
    if guest_sea_refusal(sea_path):
        return False
    parsed = parsed_sea(sea_path)
    # ``parsed_sea`` memoises a revision it has read, so it still answers
    # for a script that has lost its read permission since; ``_reading`` does not.
    if parsed.stamp is None or _reading(sea_path) is None:
        logger.warning("SEA %s: cannot be read", sea_path)
        return False
    cached = locked_call(_lock, _model_sea_cache.get, sea_path)
    if cached is not None and _verdict_holds(cached):
        return cached[1]
    verdict = False
    stamps: dict[_Watched, _Reading] = {sea_path: parsed.stamp}
    if (
        (sea_path.suffix != ".py" and not parsed.bases)
        or parsed.mentions_register_as_model
        or parsed.bases.difference(SEA_BASES)
    ):
        outer = getattr(_picker_load, "bases", None), getattr(_picker_load, "imported", None)
        asked: dict[_Watched, _Reading] = {}
        imported: dict[_Watched, _Reading] = {}
        if reads is not None:
            reads += [stamps, asked, imported]
        _picker_load.bases, _picker_load.imported = asked, imported
        sea: BaseSea | None = None
        try:
            # A base imported the ordinary way (``from parent import
            # Parent``) is re-executed before the child runs, else the
            # child would derive from its old class under its new stamp.
            # Only one that changed: a failed load also watches every
            # library module it imported, which must not run twice.
            for base, reading in cached[0].items() if cached is not None else ():
                if isinstance(base, Path) and _reading(base) != reading:
                    refresh_imported_module(base)
            sea = load_sea(sea_path)
            _refresh_bases(sea)
            if _superseded(type(sea)):
                # A base re-executed after the load (first met now, its
                # module's revision unknown before the load, or deriving
                # from a changed one): the class derives from the old module.
                sea = load_sea(sea_path)
            stamps.update(_base_stamps(sea))
            verdict = _call(_method(sea, "register_as_model")) is True
        except SeaError as exc:
            cause, errors = exc.__cause__, [exc]
            while isinstance(cause, SeaError) and all(cause is not error for error in errors):
                errors.append(cause)  # a base's failed load (a script's own chain may loop)
                cause = cause.__cause__
            left = False
            if isinstance(cause, ImportError) and isinstance(cause.name, str):
                module, name = sys.modules.get(cause.name), cause.name_from
                left = (
                    module is None
                    and _import_raised(cause)
                    and not _ran_source_of(cause.name, [*errors, cause])
                )
            elif isinstance(cause, AttributeError) and inspect.ismodule(cause.obj):
                module, name = cause.obj, cause.name
            else:
                module = name = None
            # ``from module import name`` or ``module.name`` missed the name while the module,
            # or its submodule of that name, was still being imported: it still is, or the
            # name is bound since, or the module has left ``sys.modules`` (*left*): the import,
            # another thread's, has failed.  Not the file's failure, so not cached.  (The
            # exception may be the script's own: only strings are looked up.)
            spec = getattr(module, "__spec__", None)
            if isinstance(name, str) and (
                left
                or getattr(spec, "_initializing", False)
                or name in getattr(spec, "_uninitialized_submodules", ())
                or name in getattr(module, "__dict__", ())
            ):
                return False
            logger.warning("SEA %s: register_as_model() failed", sea_path, exc_info=True)
            # The load looked for a module that was not found (recorded under its name):
            # no file names it, so its creation or install would go unread.  Not cached.
            if any(isinstance(base, str) for base in imported):
                return False
            # A base may be what broke (a parent mid-edit, or not yet
            # written): keep watching every base this load asked for
            # or imported, every one the last verdict depended on and,
            # once the script loaded, every one its class derives from
            # (what failed may be the re-execution of one imported
            # before this load), so its repair is re-read.
            for base in cached[0] if cached is not None else ():
                stamps.setdefault(base, _reading(base))
            stamps.update(imported)
            if sea is not None:
                stamps.update(_base_stamps(sea))
            # The name was missed in a module imported before this load, whose file
            # nothing above names: re-read once that module binds it (re-executed
            # for another SEA).
            owner = getattr(module, "__name__", None)
            if isinstance(owner, str) and isinstance(name, str):
                stamps[owner, name] = False
        finally:
            _picker_load.bases, _picker_load.imported = outer
        # Each base as it was read, not as it is now: one edited while
        # the load ran would otherwise lend its new revision to the
        # verdict of its old class.
        stamps.update(asked)
    locked_call(_lock, operator.setitem, _model_sea_cache, sea_path, (stamps, verdict))
    return verdict


def _verdict_holds(cached: tuple[dict[_Watched, _Reading], bool]) -> bool:
    """Whether the cached verdict *cached* still holds: all it was read from reads the same."""
    return all(_reading(base) == reading for base, reading in cached[0].items())


def _import_raised(error: ImportError) -> bool:
    """Whether a ``from module import name`` statement raised *error* itself: its traceback
    ends at that statement's instruction, not at a ``raise``.

    An ``ImportError`` a script raises of its own may name any module, one that was never
    in ``sys.modules`` as well as one that left it; that failure is the file's.
    """
    tb = error.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    return tb is not None and tb.tb_frame.f_code.co_code.startswith(
        bytes([dis.opmap["IMPORT_FROM"]]), tb.tb_lasti
    )


def _ran_source_of(module: str, errors: Iterable[BaseException]) -> bool:
    """Whether the thread *errors* (a failure and its causes) were raised on was running the
    source of *module* then: one of their tracebacks holds a frame of that module.

    Tells an import of this thread's own that failed on a name the module had not bound yet
    (a circular import: the file's failure) from a module handed over half-initialised by
    another thread's import.  What ran after the failure was raised is not on a traceback:
    ``traceback`` imports the module an ``ImportError`` names to format it for the log.
    """
    for error in errors:
        tb = error.__traceback__
        while tb is not None:
            if tb.tb_frame.f_globals.get("__name__") == module:
                return True
            tb = tb.tb_next
    return False


def _registration_base(cls: type) -> bool:
    """Whether *cls*, a class a SEA derives from, has a say in its ``register_as_model()``: a
    SEA class, or any other class that has the method (a mixin the script imports).

    The files of these classes are watched and re-executed with the script.  The file of any
    other class in the chain is watched only (:func:`_base_stamps`): a library's module must
    not run a second time for a script that merely derives from it.
    """
    return issubclass(cls, BaseSea) or hasattr(cls, "register_as_model")


def _base_stamps(sea: BaseSea) -> dict[_Watched, _Reading]:
    """Return the revision of every file the class of *sea* derives from, as its class ran.

    Every class in the chain, not only those that have a say in the registration now
    (:func:`_registration_base`): a mixin edited to gain the method, or to regain it, is a
    changed file, re-executed like any other the verdict watches
    (:func:`_registers_as_model`).  The script's own classes are not asked: its stamp was
    read before it ran, and the one its file has now may be a later edit's.

    The revision the base's module was re-executed from
    (:func:`~kiss.agents.sorcar.sea_settings.imported_revision`), not
    the file's revision now: the file may have been edited since the
    class ran, and the verdict is the old class's.  ``None`` (no
    revision matches it, so the next query re-reads) for a base with a
    say in the registration whose module was re-executed again since
    the class derived from it, and for one without whose module holds
    a class with a say in its place by now (a mixin given the method
    while this load ran: the verdict is the old class's, the revision
    read here the new one's).  The next query re-executes such a file,
    which no other class's is to be.  The file's revision now for one
    never re-executed (the bundled bases).
    The revision is read before the class is looked up: a re-execution
    publishes its module first and its revision last, so one landing
    between the two reads fails the lookup instead of lending the old
    class its revision.
    """
    stamps: dict[_Watched, _Reading] = {}
    for cls in type(sea).__mro__[1:]:
        file = _file_of(cls)
        if file is None or cls.__module__ == type(sea).__module__:
            continue
        revision = imported_revision(file) or _reading(file)
        held = getattr(sys.modules.get(cls.__module__), cls.__name__, None)
        if held is not cls and (
            _registration_base(cls) or isinstance(held, type) and _registration_base(held)
        ):
            stamps[file] = None
        else:
            stamps.setdefault(file, revision)
    return stamps


def _refresh_bases(sea: BaseSea) -> None:
    """Re-execute the changed imported bases of the class of *sea*, root first.

    Each base after every base of its own: one that derives from a
    class its module no longer holds (:func:`_superseded`, the base's
    own base re-executed before this walk or by it) is re-executed
    whatever its revision, so its class derives from the new one.
    Afterwards every base is current, and the script's own class is
    superseded exactly when the script must run again.
    """
    for cls in reversed(type(sea).__mro__[1:]):
        file = _file_of(cls)
        if file is not None and _registration_base(cls):
            refresh_imported_module(file, _superseded(cls))


def _superseded(cls: type) -> bool:
    """Whether a base of *cls* is no longer the class its module holds under its name: the
    module was re-executed since *cls* derived from it, and *cls* must be re-executed too."""
    return any(
        getattr(sys.modules.get(base.__module__), base.__name__, None) is not base
        for base in cls.__bases__
    )


MODEL_CHECK_TIMEOUT_SECONDS = 15.0
"""How long :func:`model_seas` waits for one SEA's import and ``register_as_model()``."""


class _ModelCheck(threading.Thread):
    """Decides on a thread of its own whether a script is a model-picker entry.

    Deciding it runs the script (:func:`_registers_as_model`), and the
    daemon lists the picker on a thread no Stop reaches: run there, a
    script that does not return would hold that thread for good, and
    one more with every later listing.

    Attributes:
        sea_path: The script.
        deadline: The ``time.monotonic()`` until which a listing waits
            for the verdict.
        verdict: The verdict; ``False`` until the thread has ended.
        reads: The maps the check records what it reads in, as it fills
            them (:func:`_registers_as_model`).
    """

    def __init__(self, sea_path: Path) -> None:
        super().__init__(name="sea-model-check", daemon=True)
        self.sea_path = sea_path
        self.deadline = time.monotonic() + MODEL_CHECK_TIMEOUT_SECONDS
        self.verdict = False
        self.reads: list[dict[_Watched, _Reading]] = []
        self.replacement: _ModelCheck | None = None

    def run(self) -> None:
        """Decide the verdict, then give up the script's entry in ``_model_checks``.

        A check that finds the entry is not its own (replaced before it
        got going, :func:`_model_check`) decides nothing.
        """
        try:
            if locked_call(_lock, _model_checks.get, self.sea_path) is self:
                self.verdict = _registers_as_model(self.sea_path, self.reads)
        except BaseException:  # noqa: BLE001 — a Stop the script raised itself: none lands here
            logger.warning("SEA %s: register_as_model() failed", self.sea_path, exc_info=True)
        finally:
            locked_call(_lock, _end_model_check, self)

    def outdated(self) -> bool:
        """Return whether a file the check has read so far, or a command name it resolved,
        reads differently now: the check decides on a script that is no longer the one on
        disk, its own or one its class derives from.

        A reading no file matches by design is not compared (``None``:
        a base that was missing, or re-executed since the class derived
        from it; the revision of a module still being imported): it
        differs at every listing, and each would start a thread.
        """
        return any(
            _reading(base) != reading
            for reads in list(self.reads)
            for base, reading in reads.copy().items()
            if reading is not None and reading != _MID_IMPORT
        )


_model_checks: dict[Path, _ModelCheck] = {}
"""The check of each script that is being decided for :func:`model_seas`; guarded by ``_lock``."""


def _end_model_check(check: _ModelCheck) -> None:
    """Remove the entry of *check* if it is still its own; the caller holds ``_lock``."""
    if _model_checks.get(check.sea_path) is check:
        del _model_checks[check.sea_path]


def _model_check(sea_path: Path, stale: _ModelCheck | None) -> _ModelCheck:
    """Return the check of *sea_path*: the one running unless it is *stale* (the one the
    caller found outdated), else a new one, started.

    The caller holds ``_lock`` and holds off a Stop of its thread
    (:func:`~kiss.core.tool_interrupt.call_without_injection`): one
    raised inside ``Thread.start()`` would leave the new thread waiting
    for good to run.  Entered before it is started and taken back when
    the start is refused, as a picked hook's thread is
    (:func:`_picked_hook_thread`): the thread needs ``_lock`` to see
    that the entry is its own.

    Raises:
        RuntimeError: The process is out of threads.
    """
    check = _model_checks.get(sea_path)
    if check is None or check is stale or not check.is_alive():
        previous = check
        check = _ModelCheck(sea_path)
        _model_checks[sea_path] = check
        try:
            check.start()
        except RuntimeError:
            if previous is None:
                del _model_checks[sea_path]
            else:
                _model_checks[sea_path] = previous
            raise
        if previous is not None:
            previous.replacement = check
    if stale is not None and stale is not check:
        stale.replacement = check
    return check


def _model_check_result(check: _ModelCheck, until: float) -> tuple[_ModelCheck, bool | None]:
    """Resolve the replacement and its terminal result atomically; the caller holds ``_lock``.

    ``None`` means the current check is still within its wait budget and the caller's
    (*until*). A completed check supplies its verdict; a timed-out check is omitted until
    it answers.
    """
    while check.replacement is not None:
        check = check.replacement
    if not check.is_alive():
        return check, check.verdict
    return check, None if time.monotonic() < min(check.deadline, until) else False


def _listed_as_model(sea_path: Path, until: float = float("inf")) -> bool:
    """Return whether the script at *sea_path* is a model-picker entry, for :func:`model_seas`.

    The cached verdict of :func:`_registers_as_model` while it holds.
    Otherwise the script's :class:`_ModelCheck` decides, shared by every
    listing that asks meanwhile and waited for until its deadline: a
    script whose import or ``register_as_model()`` does not return is
    logged and not listed, holds one thread however many listings ask,
    and is listed once it has answered.  A check is given up for a new
    one only once something it read has changed
    (:meth:`_ModelCheck.outdated`): the repaired script is listed
    though the old check never returns, its text run beside the old
    one's import under its own revision gate. Existing listings follow
    that replacement rather than returning the old check's default
    verdict, each replacement until its own deadline; a caller with a
    deadline of its own (*until*, a task asking about its model) waits
    for none of them past it, and a caller whose stop event is set (a
    chat's cancel or time limit) waits no longer: ``KeyboardInterrupt``
    is raised (:func:`~kiss.agents.sorcar.sea_settings.is_stop`) and
    the check goes on for the others. A listing made by the script itself, from the code its
    check runs, does not wait for that check;
    a process out of threads lists nothing it has not decided yet.
    A script that whoever is current may not run is not listed for
    them, whatever verdict is cached and whatever check is under way
    (:func:`_registers_as_model`).
    """
    if guest_sea_refusal(sea_path):
        return False
    cached = locked_call(_lock, _model_sea_cache.get, sea_path)
    if cached is not None and _verdict_holds(cached):
        return cached[1]
    check = locked_call(_lock, _model_checks.get, sea_path)
    if check is threading.current_thread():
        return False
    stale = check if check is not None and check.outdated() else None  # reads files: unlocked
    try:
        start = functools.partial(call_without_injection, _model_check, sea_path, stale)
        check = locked_call(_lock, start)
    except RuntimeError:  # the process is out of threads
        logger.warning(
            "SEA %s: register_as_model() not run; not offered as a model", sea_path, exc_info=True
        )
        return False
    # Sliced so a Stop of the calling thread lands between slices instead of after the wait.
    while True:
        if check.replacement is not None:
            check = check.replacement
            continue
        left = min(check.deadline, until) - time.monotonic()
        if check.is_alive() and left > 0:
            if stop_requested():
                raise KeyboardInterrupt
            check.join(min(0.2, left))
            continue
        # A replacement may have been installed between the link read and the deadline
        # decision. Resolve both together under the lock that installs replacements.
        check, result = locked_call(_lock, _model_check_result, check, until)
        if result is not None:
            if not result and check.is_alive():
                logger.warning(
                    "SEA %s: register_as_model() still running after %.0f s; "
                    "not offered as a model",
                    sea_path, MODEL_CHECK_TIMEOUT_SECONDS,
                )
            return result


def model_sea_revision(sea_path: Path) -> Hashable:
    """Return the revision of the script at *sea_path*, as the model picker watches it.

    It is what everything its picker verdict depends on reads now (the script, each base its
    class derives from and each name it resolved, :func:`_registers_as_model`), so an edit of
    any of them is another revision, a base's that the script does not name too; the
    script's own :func:`~kiss.agents.sorcar.sea_settings.file_stamp` while no verdict is
    cached.
    """
    cached = locked_call(_lock, _model_sea_cache.get, sea_path)
    if cached is None:
        return file_stamp(sea_path)
    return frozenset((watched, _reading(watched)) for watched in cached[0])


def model_seas(only: str | None = None) -> dict[str, Path]:
    """Return the registered SEAs that are model-picker entries, by command name.

    A SEA is a model-picker entry when its ``register_as_model()``
    returns ``True``.  The daemon offers each entry in the model picker
    under its command name; a task run with such a pick goes through
    the SEA (``task_runner._picker_sea``).  A SEA that takes
    longer than :data:`MODEL_CHECK_TIMEOUT_SECONDS` to answer is left
    out until it has (:func:`_listed_as_model`), so one that never
    does cannot keep the picker from listing the others.  The SEAs are
    asked one after the other.  A guest of the machine is offered the
    entries a guest may run (:func:`guest_sea_refusal`), the owner all
    of them, whoever asked first.

    Args:
        only: The one command name to ask about instead of every
            registered one: whether a model of that name is offered is
            then known in the time of one check, however many SEAs are
            slow to answer.  What a task asks about its model: a name
            that is no registered command (every real model name) costs
            one dict lookup and touches no script, and a script that
            does not answer holds the task for that time at most
            (however often the script is edited meanwhile, each edit
            a new check), open to its Stop, and counts as no entry
            until it has answered.

    Returns:
        ``{command_name: absolute_sea_path}``, sorted by name.
    """
    if only is None:
        return {name: path for name, path in registered_entries() if _listed_as_model(path)}
    path = _warm_path(only)
    until = time.monotonic() + MODEL_CHECK_TIMEOUT_SECONDS
    return {} if path is None or not _listed_as_model(path, until) else {only: path}


def model_sea(name: str, bundled: bool = False) -> Path | None:
    """Return the script of the model-picker SEA *name*, or ``None``.

    Reads the registry snapshot only: a *name* that is no registered
    command (every real model name) costs one dict lookup and touches no
    script.  The picker offers a SEA only once the registry holds it
    (the watcher refreshes every :data:`_WATCHER_POLL_SECONDS`), so
    unlike :func:`get_command` a miss here does not rescan the folders.
    A registered script is asked on the calling thread
    (:func:`_registers_as_model`), where an import this thread is part
    of can end, and holds that thread for as long as it takes to
    answer.  A caller that must not be held (a task looking up its
    model) asks ``model_seas(name)`` instead.

    Args:
        name: The model-picker value, e.g. ``"autorouter"`` or
            ``"gpt-6-astra"``.
        bundled: Look *name* up among the commands the package ships
            (:func:`bundled_commands`) instead of the registry: what
            ``sea lint`` asks about a bundled script, whose findings
            must not depend on what ``SEAS.md`` registers.

    Returns:
        The absolute SEA path when *name* is a registered (or, with
        *bundled*, a bundled) command whose ``register_as_model()``
        returns ``True`` and whose script whoever is current may run
        (:func:`guest_sea_refusal`), else ``None``.
    """
    if not name:
        return None
    path = bundled_commands().get(name) if bundled else _warm_path(name)
    if path is None or not _registers_as_model(path):
        return None
    return path


def sea_description(sea: BaseSea) -> str:
    """Return the ``description()`` text of *sea*: the text ``/xxx help`` shows the user.

    Raises:
        SeaError: When ``description()`` raises or returns
            anything but a non-empty string (a command must describe
            itself in one sentence).
    """
    method = _method(sea, "description")
    text = _check_text(_label(method), _call(method))
    if not text.strip():
        raise SeaError(
            f"SEA {str(sea.path)!r}: description() must return a non-empty string"
        )
    return text.strip()


CHECK_SAMPLE_TASK = "<the task text>"
"""The task :func:`sea_check` hands ``prompt(task)``; ``{task_id}`` becomes ``<task id>``."""

RESERVED_SUBCOMMANDS = ("help", "check")
"""The ``/xxx <word>`` prompts the daemon answers itself instead of running the SEA."""


@dataclass(frozen=True)
class SeaCheck:
    """What :func:`check_sea` found: the one evaluation ``sea_check`` and the linter read.

    Attributes:
        seas: The loaded SEAs (:func:`sea_layers`).
        cmd: The ``run`` command for :data:`CHECK_SAMPLE_TASK` with the
            SEA's overrides applied (``sea_apply.apply_run``).
        description: The ``description()`` text (``""`` when not
            required and absent).
        settings: The effective settings (:func:`base_settings`), the
            ones ``cmd`` carries.
        tools: What ``tools()`` adds to an empty toolset.
    """

    seas: list[BaseSea]
    cmd: dict[str, Any]
    description: str
    settings: dict[str, Any]
    tools: list[Any]


def check_sea(sea_path: Path, require_description: bool = True) -> SeaCheck:
    """Load the SEA at *sea_path* the way a run would and exercise every method.

    The daemon's own path (``load_layers``, :func:`evaluate_sea` and
    ``sea_apply.apply_run`` on a ``run`` command for
    :data:`CHECK_SAMPLE_TASK`), so a SEA that
    reads the run command from those frames works; then the hooks are
    applied to sample values and the ``description()`` and
    model-picker methods are checked.  Each method runs as often as a
    run makes it run; the result carries the merged settings and the
    tools (what a run gets), not the per-class ``settings`` dicts
    (``own_settings`` / ``inherited_settings`` run those again when the
    linter needs them).

    Args:
        sea_path: The SEA's file.
        require_description: Whether an empty ``description()`` is an
            error (it is for a ``/command``; a SEA only loaded by path
            or used as a base class needs none).

    Returns:
        The :class:`SeaCheck`.

    Raises:
        SeaError: The SEA breaks the contract, in the words the daemon
            would use.
    """
    # Imported here: ``sea_apply`` imports this module.
    from kiss.agents.sorcar.sea_apply import apply_run, load_layers

    cmd: dict[str, Any] = {
        "seaPath": str(sea_path), "prompt": CHECK_SAMPLE_TASK, "parentTaskId": "<task id>",
    }
    seas = load_layers(cmd)
    run = evaluate_sea(seas, CHECK_SAMPLE_TASK, "<task id>")
    apply_run(cmd, seas, run)
    run.system_prompt_hook("<the system prompt>")
    tools = run.tools_hook([])
    run.tool_call_hook("finish", {})
    run.llm_call_hook([])
    run.llm_response_hook(LLMReply("<the model's reply>"))
    description = ""
    if require_description or defines(seas, "description"):
        description = sea_description(seas[-1])
    registers = _call(_method(seas[-1], "register_as_model"))
    if not isinstance(registers, bool):
        raise SeaError(
            f"register_as_model() of SEA {str(sea_path)!r} must return a bool, "
            f"got {type(registers).__name__}"
        )
    # Not called: picking the SEA as a model has side effects (the
    # bundled autorouter schedules a cron job); only its shape is checked.
    picked = _method(seas[-1], "on_picked_as_model")
    try:
        inspect.signature(picked).bind("<work_dir>")
    except (TypeError, ValueError) as exc:
        raise SeaError(
            f"{_label(picked)} must accept the work directory as its one argument: {exc}"
        ) from exc
    return SeaCheck(seas, cmd, description, run.settings, tools)


def sea_check(name: str, sea_path: Path) -> str:
    """Load the SEA *name* at *sea_path* and report what a run of it would use.

    What ``/xxx check`` shows, so a SEA author sees the effect of the
    class without running a task: the classes of its inheritance
    chain, the effective settings, the model a run takes, the names of
    the tools ``tools()`` adds to an empty toolset, which methods are
    defined, and the prompt ``prompt(task)`` yields for
    :data:`CHECK_SAMPLE_TASK`.  A broken SEA yields the first error
    instead, in the words the daemon would use.

    Args:
        name: The command name.
        sea_path: The SEA's file.

    Returns:
        The report, one item per line.
    """
    try:
        check = check_sea(sea_path)
    except SeaError as exc:
        return f"/{name} is broken: {exc}"
    seas, settings = check.seas, check.settings
    model = settings.get("model") or "the calling task's model (else the default model)"
    classes = [
        cls.__name__ for cls in reversed(type(seas[-1]).__mro__) if issubclass(cls, BaseSea)
    ]
    defined = [
        method for method in (
            "system_prompt", "prompt", "tools", "llm_call_hook", "tool_call_hook",
            "llm_response_hook", "register_as_model", "on_picked_as_model",
        ) if defines(seas, method)
    ]
    lines = [
        f"/{name}: {check.description}",
        "classes: " + " > ".join(classes),
        f"settings: {_settings_text(settings)}",
        f"model: {model}",
        "tools added: " + (", ".join(_tool_name(tool) for tool in check.tools) or "none"),
        "methods defined: " + (", ".join(defined) or "none"),
        f"prompt for {CHECK_SAMPLE_TASK}: {check.cmd['prompt']}",
    ]
    if "description" not in vars(type(seas[-1])):
        lines.append("note: description() comes from a base class")
    return "\n".join(lines)


def _settings_text(settings: dict[str, Any]) -> str:
    """Return *settings* as JSON with sorted keys, for the ``check`` report.

    A value json cannot write (a ``model_config`` whose keys mix types
    and so cannot be sorted, an object whose ``__str__`` raises) is
    named in place of the text: the report is never an exception.
    """
    try:
        return json.dumps(settings, sort_keys=True, default=str)
    except BaseException as exc:  # noqa: BLE001 — an untrusted value may raise anything
        if is_stop(exc):
            raise
        return f"not JSON ({safe_message(exc)})"


def _tool_name(tool: Any) -> str:
    """Return the name a run registers a tool callable under: its ``__name__``, else ``""``."""
    name = getattr(tool, "__name__", None)
    return name if isinstance(name, str) else ""


def help_text_if_command(prompt: str) -> str | None:
    """Return the daemon's own answer when *prompt* is ``/xxx help`` or ``/xxx check``.

    ``help`` and ``check`` (case-insensitive, nothing after them) are
    the sub-tasks every command reserves (:data:`RESERVED_SUBCOMMANDS`):
    instead of relaying them to the SEA, the daemon answers ``help``
    with the return value of the SEA's ``description()`` and ``check``
    with :func:`sea_check`'s report.

    Args:
        prompt: The raw user prompt (as submitted by the client).

    Returns:
        The description or the check report when *prompt* is
        ``/xxx help`` / ``/xxx check`` for a registered command
        ``xxx``, else ``None``.

    Raises:
        SeaError: Propagated from :func:`sea_description` when the
            SEA is broken or lacks ``description()`` (``help`` only;
            ``check`` reports the error as its text).
    """
    if not isinstance(prompt, str):
        return None
    parsed = _split_slash_command(prompt)
    if parsed is None or parsed[1].lower() not in RESERVED_SUBCOMMANDS:
        return None
    sea_path = get_command(parsed[0])
    if sea_path is None:
        return None
    if parsed[1].lower() == "check":
        return sea_check(parsed[0], sea_path)
    return _description_of(sea_path)


def _description_of(sea_path: Path) -> str:
    """Load the SEA script at *sea_path* and return its ``description()`` text.

    Raises:
        SeaError: The script fails to load or to describe itself (:func:`sea_description`).
    """
    return sea_description(load_sea(sea_path))


NAMED_COMMANDS_HEADING = "# Slash commands the user named"
"""The heading of the block :func:`named_commands_help` returns."""

DESCRIPTION_TIMEOUT_SECONDS = 15.0
"""How long :func:`named_commands_help` waits for the scripts of the commands a prompt names,
all together."""

DESCRIBERS_PER_SCRIPT = 2
"""How many threads read one script's description at a time (:func:`_describer`): one on its
text as it is, beside one that has not returned from an earlier text."""

_Described = tuple[Path, tuple[int, int, int] | None]
"""A script whose description is read: its path and the stamp its file had when a prompt asked
(:func:`~kiss.agents.sorcar.sea_settings.file_stamp`), so a script edited since is another."""


class _Describer(threading.Thread):
    """Reads a script's ``description()`` on a thread of its own, for :func:`named_commands_help`.

    Reading it runs the script.  On the thread of a task that merely names the command, a
    script that does not return would hold that task and every later one of its chat, deaf
    to their Stop.

    Attributes:
        script: The script.
        deadline: The ``time.monotonic()`` until which a prompt waits for the thread.
        text: The description; ``""`` until the thread has ended, and for a script that
            fails to load or to describe itself.
        asker: The context of the prompt that started the thread: the script runs as for
            it, and the text is that prompt's alone.
    """

    def __init__(self, script: _Described) -> None:
        super().__init__(name="sea-description", daemon=True)
        self.script = script
        self.deadline = time.monotonic() + DESCRIPTION_TIMEOUT_SECONDS
        self.text = ""
        self.asker = contextvars.copy_context()

    def run(self) -> None:
        """Read the description, then give up the script's entry in ``_describers``.

        A thread that finds the entry is not its own (replaced before it got going,
        :func:`_describer`) reads nothing.
        """
        try:
            if locked_call(_lock, _describers.get, self.script) is self:
                self.text = self.asker.run(_description_of, self.script[0])
        except SeaError:
            pass  # left out of the prompt, as when the script failed on the task's thread
        finally:
            locked_call(_lock, _end_describer, self)


_describers: dict[_Described, _Describer] = {}
"""The thread reading each script's description; guarded by ``_lock``."""


def _end_describer(describer: _Describer) -> None:
    """Remove the entry of *describer* if it is still its own; the caller holds ``_lock``."""
    if _describers.get(describer.script) is describer:
        del _describers[describer.script]


def _describer(script: _Described, deadline: float) -> tuple[_Describer, bool]:
    """Return the thread reading the description of *script* and whether this call started
    it: the one running, else a new one.

    A script edited again and again while its description does not answer would hold one
    more thread with each edit: with :data:`DESCRIBERS_PER_SCRIPT` threads on its texts,
    the one started last is returned instead of a new one, for the prompt to wait for.

    The caller holds ``_lock``.  Entered before it is started and taken back when the
    start is refused, as a picked hook's thread is (:func:`_picked_hook_thread`).

    Raises:
        RuntimeError: The process is out of threads.
        TimeoutError: A thread was to be started and *deadline*, the prompt's, has passed
            (it waited for ``_lock``).
    """
    describer = _describers.get(script)
    if describer is not None and describer.is_alive():
        return describer, False
    alive = [d for (path, _), d in _describers.items() if path == script[0] and d.is_alive()]
    if len(alive) >= DESCRIBERS_PER_SCRIPT:
        return max(alive, key=operator.attrgetter("deadline")), False
    if time.monotonic() >= deadline:
        raise TimeoutError("the prompt's time ran out before the script was started")
    describer = _Describer(script)
    _describers[script] = describer
    try:
        call_without_injection(describer.start)
    except RuntimeError:
        del _describers[script]
        raise
    return describer, True


def _description_by(sea_path: Path, deadline: float) -> str | None:
    """Return the ``description()`` of the script at *sea_path* as the calling prompt reads it,
    ``""`` for a script that fails, ``None`` for one that has not answered by *deadline*.

    Read on a thread of its own (:class:`_Describer`), in the context of this prompt: a
    script may describe itself by the run that asks (its project's settings).  One script
    is read by one thread at a time: a prompt that finds another's thread on it waits for
    that thread, until its deadline at most, and then asks for itself.  So a script that
    does not answer holds one thread however many prompts name it, none of them waits for
    it past the deadline of the first, and nothing is waited for (``_lock`` included) or
    started once *deadline* has passed.  An edited script is another script: it is read
    though the thread on its old text has not returned, while the script holds fewer than
    :data:`DESCRIBERS_PER_SCRIPT` threads (:func:`_describer`).

    Raises:
        RuntimeError: The process is out of threads.
    """
    script = sea_path, file_stamp(sea_path)
    while (left := deadline - time.monotonic()) > 0:
        try:
            describer, started_here = locked_call(
                _lock, _describer, script, deadline, acquire_timeout=left
            )
        except TimeoutError:  # ``_lock`` was not had by the deadline
            return None
        # Sliced so a Stop of the calling thread lands between slices instead of after the wait.
        while describer.is_alive():
            left = min(deadline, describer.deadline) - time.monotonic()
            if left <= 0:
                return None
            describer.join(min(0.2, left))
        if started_here:
            return describer.text
    return None


def named_commands_help(task: str, earlier: Iterable[str] = ()) -> str:
    """Return the ``/xxx help`` text of every registered command *task* or *earlier* name.

    A task told to "use /write_paper" otherwise sees only the name.  A text
    names command ``xxx`` with ``/xxx`` at its start or after whitespace,
    an opening bracket, a quote or Markdown emphasis; ``~/xxx``,
    ``a/xxx``, ``/xxx/``, ``/xxx.py``, ``/xxx?q=1``, ``/xxx#a`` and the
    Markdown link target ``[t](/xxx)`` do not.

    Each description is read on a thread of its own, one command after
    the other (:func:`_description_by`), and the prompt waits
    :data:`DESCRIPTION_TIMEOUT_SECONDS` for all of them together: a
    script that has not answered by then holds one thread, no later
    prompt waits for it or runs it again until it has answered or was
    edited (:data:`DESCRIBERS_PER_SCRIPT` threads at most, however often
    it is edited), and the commands named after it are left out of this
    prompt.

    Args:
        task: The task.  One that invokes a registered command itself (a
            bare ``/xxx`` that fell back to a plain prompt) gets no
            block, so that SEA file stays executed once.
        earlier: Earlier tasks of the chat.

    Returns:
        A prompt block: :data:`NAMED_COMMANDS_HEADING`, how to run a
        command, and one ``- `/xxx`: <description()>`` line per named
        command in order of first mention; ``""`` when none is named.
        A command whose SEA fails to load, does not answer in time or is
        not for whoever is current (:func:`guest_sea_refusal`) is left out.
    """
    texts = [task, *earlier]
    names = dict.fromkeys(name for text in texts for name in _MENTION_RE.findall(text))
    if not names:
        return ""
    registry = dict(registered_entries())
    invoked = _split_slash_command(task)
    if invoked is not None and invoked[0] in registry:
        return ""
    lines = []
    deadline = time.monotonic() + DESCRIPTION_TIMEOUT_SECONDS
    for name in names:
        path = registry.get(name)
        if path is None or guest_sea_refusal(path):
            continue
        try:
            text = _description_by(path, deadline)
        except RuntimeError:  # the process is out of threads
            logger.warning("SEA %s: description() not run", path, exc_info=True)
            continue
        if text is None:
            logger.warning("SEA %s: description() not read in time; /%s not described", path, name)
        elif text:
            lines.append(f"- `/{name}`: {text}")
    if not lines:
        return ""
    return "\n".join([
        NAMED_COMMANDS_HEADING,
        'Each is an agent; run one with run_agent(agent="<name>", task="...") when the '
        "task calls for it.  What each does:",
        *lines,
    ])


def slash_command(prompt: str) -> tuple[str, Path] | None:
    """Split a ``/xxx text`` prompt into the SEA to run and its task.

    The daemon runs the SEA directly on the trailing text — the same
    run ``run_agent(agent="xxx", task=text)`` makes, with the SEA's
    ``settings()`` and getters applied by ``apply_sea``.  The SEA file
    is not executed here: a bare ``/xxx`` comes back as ``("", path)``
    and the caller, which loads the SEA anyway, decides whether its
    ``prompt()`` supplies a default task (see :func:`slash_command_task`).

    Args:
        prompt: The raw user prompt (as submitted by the client).

    Returns:
        ``(task_text, sea_path)`` when *prompt* starts with a registered
        command followed by text other than ``help`` or ``check`` (which
        :func:`help_text_if_command` answers), or by nothing; else
        ``None`` — the prompt runs as an ordinary task.
    """
    if not isinstance(prompt, str):
        return None
    parsed = _split_slash_command(prompt)
    if parsed is None:
        return None
    command, task_text = parsed
    if task_text.lower() in RESERVED_SUBCOMMANDS:
        return None
    sea_path = get_command(command)
    if sea_path is None:
        return None
    return task_text, sea_path


def slash_command_task(prompt: str) -> tuple[str, Path] | None:
    """:func:`slash_command`, with a bare ``/xxx`` resolved by executing its SEA.

    A bare ``/xxx`` runs the SEA on the empty task when its ``prompt()``
    turns that into text (the SEA has a default task, as ``/sync`` has);
    a SEA that passes the empty task through (the stock
    :class:`BaseSea`) has nothing to run, so the bare command stays an
    ordinary prompt.  A ``prompt()`` should append its default to the
    task rather than substitute it for an empty one, so a caller that
    prefixes text of its own (the cron preamble) keeps the default too.

    Args:
        prompt: The raw user prompt (as submitted by the client).

    Returns:
        As :func:`slash_command`, except ``None`` for a bare command
        whose SEA has no default task.

    Raises:
        SeaError: Propagated from :func:`load_sea` / :func:`base_prompt`
            when the SEA of a bare command is broken.
    """
    parsed = slash_command(prompt)
    if parsed is not None and not parsed[0] and not base_prompt([load_sea(parsed[1])], ""):
        return None
    return parsed


def start_registry_watcher(
    poll_interval: float = _WATCHER_POLL_SECONDS,
) -> None:
    """Start the background poller that keeps the registry fresh.

    Idempotent — a second call while the watcher is alive is a
    no-op — and safe to call from any thread.  The watcher runs as
    a daemon thread so it never blocks interpreter shutdown.

    Nothing is scanned here: the first rescan is the poller's first
    step.  The daemon calls this on its event loop once its listeners
    are up, and a rescan parses every SEA script it finds.  Made
    here, it kept every client that had connected by then without an
    answer for as long as it took, seconds on a busy machine and more
    than a handshake waits.  A lookup that comes before the first
    rescan is published fills the registry itself
    (:func:`list_commands`).

    Args:
        poll_interval: Seconds between rescans.  Bounded below at
            0.1 s to keep tests fast and above at 60 s to keep it
            useful.
    """
    global _watcher_thread, _watcher_stop
    interval = max(0.1, min(60.0, float(poll_interval)))
    # Create, start and publish the thread in one critical section so
    # ``stop_registry_watcher`` can never join an unstarted thread and a
    # concurrent second start cannot spawn a second poller.
    with _lock:
        if _watcher_thread is not None and _watcher_thread.is_alive():
            return
        stop = threading.Event()
        thread = threading.Thread(
            target=_watcher_loop,
            args=(interval, stop),
            name="kiss-sea-registry-watcher",
            daemon=True,
        )
        thread.start()
        _watcher_thread, _watcher_stop = thread, stop


def stop_registry_watcher(timeout: float = 5.0, unless_subscribed: bool = False) -> None:
    """Stop the background poller (used by the daemon on shutdown).

    Signals the watcher to exit and joins it within *timeout* seconds;
    a poller that outlives the timeout is left as a daemon thread
    (daemon threads die with the interpreter).  Idempotent.

    Args:
        timeout: Seconds to wait for the poller to end.
        unless_subscribed: Leave the poller running while a callback is
            subscribed: a daemon that has unsubscribed stops it for
            itself, not for another daemon of the process.  The look
            and the stop are one step under the registry's lock, so a
            daemon that subscribes meanwhile is either seen here or
            finds no poller and starts one
            (:func:`start_registry_watcher`).
    """
    global _watcher_thread, _watcher_stop
    with _lock:
        if unless_subscribed and _subscribers:
            return
        thread, stop = _watcher_thread, _watcher_stop
        _watcher_thread = _watcher_stop = None
        if thread is None or stop is None:
            return
        stop.set()
    thread.join(timeout=timeout)


def _watcher_loop(interval: float, stop: threading.Event) -> None:
    """Body of the background poller thread.

    Rebuilds the registry at once and then every *interval* seconds,
    until *stop* (this poller's own event) is signalled.  Every rescan
    is wrapped in ``try/except`` so a transient filesystem error (e.g.
    a folder that appears mid-edit) cannot kill the watcher.  A rescan
    that ends after the stop is not published (:func:`_swap_registry`).
    """
    while not stop.is_set():
        try:
            scan = next(_scan_numbers)
            _publish(scan, _scan_sources(_read_seas_md_folders()), unless=stop)
        except Exception:  # pragma: no cover - watcher must never die
            logger.debug("SEA registry rescan failed", exc_info=True)
        stop.wait(interval)
