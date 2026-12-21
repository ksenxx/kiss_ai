# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Machine agent — registers, forgets, renames and lists remote Sorcar machines.

``/machine add [name] <address> [password]``, ``/machine remove <name>``,
``/machine rename <name> <new name>`` and ``/machine list`` edit the
registry of :mod:`kiss.agents.sorcar.machines` (``$KISS_HOME/machines.json``).  The
address is either ``user@host[:port]``, an SSH login (one ssh command
hands this machine's key to the daemon running there and brings that
machine's key back, so no password is needed: ``/machine add
ksen@10.0.0.5``), or the ``https://`` URL the machine's daemon is
reached at (its tunnel URL, or ``https://host:port``) with the
machine's remote password, which is proved and never sent.  The name
defaults to the host.

From then on the two machines dial each other at their URLs and know
each other by their keys; no password is stored.  The added machine
and every machine added before learn each other.  Once a machine is
registered the CHATS panel lists its tasks next to the local ones
(de-duplicated by task id) and can be filtered by machine name.
``/machine list`` asks each machine what it is made of and shows its
cores, RAM and disk size (:mod:`kiss.server.machine_specs`).
"""

from __future__ import annotations

from typing import Any

from kiss.agents.seas.base.base_sea import WorkerSea
from kiss.agents.sorcar.machines import (
    AddedUnreachableError,
    Machine,
    MachineError,
    add_and_introduce,
    added_summary,
    load_machines,
    local_machine_name,
    own_fingerprint,
    ping_machine,
    remove_and_tell,
    removed_summary,
    rename_machine,
)
from kiss.server import machine_specs, users

SYSTEM_PROMPT = """You maintain the registry of remote Sorcar machines.

The prompt is one request, in command form or plain English: `add [name]
<address> [password]`, `remove <name>`, `rename <name> <new name>` or `list`.
Make one tool call:
- add: `machine_add(name, address, password)`. The address is `user@host[:port]`
  (SSH login, no password) or the `https://` URL of the machine (its tunnel URL
  or `https://host:port`, with the machine's remote password).
  Pass "" for a missing name (`add ksen@10.0.0.5`) or password.
- remove: `machine_remove(name)`.
- rename: `machine_rename(name, new_name)`.
- list: `machine_list()`.
Then call `finish` with `success=true` and the tool's text as `summary_in_html`,
wrapped in `<p>`/`<ul>` and nothing more. If the request is none of these, or a
required part is missing, finish with `success=false` and one sentence saying
what is expected. Never retry a failed tool call.
"""


class MachineSea(WorkerSea):
    """The ``/machine`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/machine help``."""
        return (
            "Registers, forgets, renames or lists remote Sorcar machines whose tasks the CHATS "
            "panel shows next to the local ones: `/machine add user@host` (an SSH login, used "
            "once to exchange the machines' keys; no password), `/machine add <name> "
            "<https://url> <password>` (the machine's tunnel URL or `https://host:port`, and its "
            "remote password), `/machine remove <name>`, `/machine rename <name> <new name>`, "
            "`/machine list`. An added machine and the machines added before learn each other."
        )

    def system_prompt(self, system_prompt: str) -> str:
        """Return the agent's base system prompt (:data:`SYSTEM_PROMPT`)."""
        return SYSTEM_PROMPT

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """A $1 worker with only the registry tools; ``tool_profile`` is locked."""
        return settings | {
            "tool_profile": "none",
            "locked": ["tool_profile"],
            "max_budget": 1.0,
        }

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return *tools* plus the registry tools (add, remove, rename, list)."""
        return tools + [machine_add, machine_remove, machine_rename, machine_list]


def machine_add(name: str, address: str, password: str = "") -> str:
    """Register a remote Sorcar machine and link it with the machines registered already.

    The two machines exchange their keys, and the machine is dialled
    once before the call returns, so a wrong address or password is
    reported instead of stored.  The machines registered before are
    told about the new one.

    Args:
        name: Short label (letters, digits, ``.``, ``_``, ``-``); empty
            means the address's host.
        address: ``user@host[:port]``, an SSH login (key-based) used
            once to exchange the keys with the ``kiss-web`` running
            there; no password.  Or the ``https://`` URL that
            ``kiss-web`` is reached at (its tunnel URL, or
            ``https://host:port``, port 8787 for a bare host) with
            *password*.
        password: The machine's remote password for an ``https://``
            address; empty for an SSH login.

    Returns:
        What was done: where the machine is dialled, its key's
        fingerprint and the machines it was introduced to; the same
        after the words that the machine is added and cannot be
        dialled; or the error line when the machine could not be
        registered.
    """
    try:
        return added_summary(add_and_introduce(
            name, address, password, users.machine_users(), users.owner(),
            providers=users.machine_user_providers(),
        ))
    except AddedUnreachableError as exc:
        return str(exc)  # registered all the same: its message says so
    except MachineError as exc:
        return f"Not registered: {exc}"


def _where(machine: Machine) -> str:
    """Return the URL *machine* is dialled at, with its ssh login when it has one."""
    return f"{machine.address()} ({machine.url})" if machine.ssh else machine.address()


def _with_specs(line: str, specs: object) -> str:
    """Return *line* followed by *specs* as text; alone when no part of them is known."""
    return f"{line}  {machine_specs.specs_text(specs)}".rstrip()


def _status(machine: Machine) -> str:
    """Return ``reachable`` and the specs of *machine*, or the reason its daemon cannot be used."""
    try:
        pong = ping_machine(machine, specs=True)
    except MachineError as exc:
        return str(exc)
    if "specs" not in pong:
        return "reachable  specs unknown (its daemon is older)"
    return _with_specs("reachable", pong["specs"])


def machine_remove(name: str) -> str:
    """Forget a registered machine, and have it forget this one.

    The machines it was introduced to keep their own links to it.

    Args:
        name: The machine's name as shown by :func:`machine_list`.

    Returns:
        A confirmation line, which says so when the machine could not
        be told and this machine has to be removed there as well; or
        a line saying no such machine is registered.
    """
    try:
        untold = remove_and_tell(name)
    except MachineError as exc:
        return f"Not removed: {exc}"
    if untold is None:
        return f"No machine named '{name}' is registered."
    return removed_summary(name, untold)


def machine_rename(name: str, new_name: str) -> str:
    """Call a registered machine by another name on this machine.

    The name is this machine's label for the other one, which is not
    told and keeps the names it has elsewhere.  The tabs headed to the
    machine and what else the daemon here keeps under the name follow
    as soon as the daemon sees the registry changed.

    Args:
        name: The machine's name as shown by :func:`machine_list`.
        new_name: The name it gets (letters, digits, ``.``, ``_``,
            ``-``), which no other machine has and which is not a
            name of this machine.

    Returns:
        A confirmation line, or the line saying why the machine keeps
        its name.
    """
    try:
        renamed = rename_machine(name, new_name)
    except MachineError as exc:
        return f"Not renamed: {exc}"
    if renamed.name == name:
        return f"Machine '{name}' is called that already."
    return f"Machine '{name}' is now called '{renamed.name}'."


def machine_list() -> str:
    """List the registered machines with their address, key, reachability and specs.

    Returns:
        This machine's own line (its name, its key's fingerprint,
        which the other machines show for it, and its specs), then
        one line per machine (``name  address  key <fingerprint>
        reachable  <specs>|<error>``, the address being ``ssh
        user@host (https://url)`` or the URL) or a line saying none
        is registered.  The specs read ``80 cores, 314 GiB RAM, 2 TiB
        disk`` (:func:`kiss.server.machine_specs.specs_text`); a
        machine whose daemon is older than the question is listed
        with ``specs unknown (its daemon is older)``.
    """
    own = _with_specs(
        f"This machine: {local_machine_name()}  key {own_fingerprint() or 'none'}",
        machine_specs.specs(),
    )
    machines = load_machines()
    if not machines:
        return f"{own}\nNo remote machine is registered."
    return "\n".join([own, *(
        f"{m.name}  {_where(m)}  key {m.fingerprint() or 'none yet'}  {_status(m)}"
        for m in machines
    )])
