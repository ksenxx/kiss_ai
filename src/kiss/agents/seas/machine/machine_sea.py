# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Machine agent — registers, forgets and lists remote Sorcar machines.

``/machine add [name] <address> [password]``, ``/machine remove <name>``
and ``/machine list`` manage the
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
and every machine added before learn each other, and so do the
machines that each of them had: adding a machine adds the machines
added to it.  Once a machine is registered the CHATS panel lists its
tasks next to the local ones (de-duplicated by task id) and can be
filtered by machine name.
``/machine list`` asks each machine what it is made of and shows its
cores, RAM and disk size (:mod:`kiss.server.machine_specs`).

An add over ssh can stop at something the other machine lacks: this
machine's key, a running daemon, a tunnel.  The agent has one tool for
each (``machine_bootstrap_ssh``, ``machine_bootstrap_daemon``,
``machine_setup_tunnel``), which looks first and changes the other
machine only when called with ``confirm=True``, after the user said yes
to the agent's question (``ask_user_question``).
"""

from __future__ import annotations

from typing import Any

from kiss.agents.seas.base.base_sea import WorkerSea
from kiss.agents.seas.machine.machine_bootstrap_daemon import machine_bootstrap_daemon
from kiss.agents.seas.machine.machine_bootstrap_ssh import machine_bootstrap_ssh
from kiss.agents.seas.machine.machine_setup_tunnel import machine_setup_tunnel
from kiss.agents.sorcar.machines import (
    RENAME_REFUSED,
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
)
from kiss.server import machine_specs, users

SYSTEM_PROMPT = """You maintain the registry of remote Sorcar machines.

The prompt is one request, in command form or plain English: `add [name]
<address> [password]`, `remove <name>` or `list`.
Make one tool call:
- add: `machine_add(name, address, password)`. The address is `user@host[:port]`
  (SSH login, no password) or the `https://` URL of the machine (its tunnel URL
  or `https://host:port`, with the machine's remote password).
  Pass "" for a missing name (`add ksen@10.0.0.5`) or password.
- remove: `machine_remove(name)`.
- list: `machine_list()`.
Then call `finish` with `success=true` and the tool's text as `summary_in_html`,
wrapped in `<p>`/`<ul>` and nothing more. If the request is none of these, or a
required part is missing, finish with `success=false` and one sentence saying
what is expected. Never retry a failed tool call.

The one exception is a `machine_add` of an SSH login whose text names one of
three obstacles. Each has a tool, called with that login as `address`:
- `Permission denied (publickey)`: `machine_bootstrap_ssh` (the machine does not
  accept this machine's key);
- `no Sorcar daemon is running on`, or `did not answer: it is not running`:
  `machine_bootstrap_daemon` (Sorcar is not installed there, or its daemon is
  stopped);
- `is added, but its daemon answered the enrolment and cannot be dialled`:
  `machine_setup_tunnel` (its daemon needs a tunnel to be reached).
Remove the obstacle like this:
1. Call its tool without `confirm`. That call changes nothing on the other
   machine: its text says what it found and what to do next. Do what it says.
2. A call with `confirm=True` changes the other machine. Before each one, ask the
   user with `ask_user_question` whether to do it, and say what will be changed
   on which machine. Make the call only after an answer that clearly agrees.
3. What a tool's text gives for the user (a sign-in link, a command to run) goes
   into an `ask_user_question` question as plain text and in full; go on when the
   user answers that it is done.
4. When a tool's text says to call `machine_add` again, call it with the
   arguments of the first call. If its text names another of the three
   obstacles, remove that one the same way. If it names the same obstacle again
   although the tool found nothing to do or said it is removed, stop.
Stop when the machine is added, when the user did not agree or cannot be asked,
or at a limit: at most two `confirm=True` calls of each tool and four
`machine_add` calls in one request. Then call `finish`: `success=true` only when
the last `machine_add` added the machine and dialled it; `summary_in_html` holds
the text of the last `machine_add`, what the tools found and did, and, as plain
text in full, every link and command the user still needs. Report nothing as
done that no tool reported as done.
"""


class MachineSea(WorkerSea):
    """The ``/machine`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/machine help``."""
        return (
            "Registers, forgets or lists remote Sorcar machines whose tasks the CHATS "
            "panel shows next to the local ones: `/machine add user@host` (an SSH login, used "
            "once to exchange the machines' keys; no password), `/machine add <name> "
            "<https://url> <password>` (the machine's tunnel URL or `https://host:port`, and its "
            "remote password), `/machine remove <name>`, "
            "`/machine list`. An added machine and the machines added before learn each other, "
            "and so do the machines each of them had: adding a machine adds the machines "
            "added to it."
        )

    def prompt(self, task: str) -> str:
        """Reject the former rename command before a model can try to carry it out."""
        words = task.split(maxsplit=1)
        if words and words[0].casefold() == "rename":
            raise ValueError(RENAME_REFUSED)
        return task

    def system_prompt(self, system_prompt: str) -> str:
        """Return the agent's base system prompt (:data:`SYSTEM_PROMPT`)."""
        return SYSTEM_PROMPT

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """A $3 worker whose one built-in tool asks the user; ``tool_profile`` is locked.

        The profile ``user`` is ``ask_user_question`` and ``talk``;
        :meth:`tools` leaves ``talk`` out.
        """
        return settings | {
            "tool_profile": "user",
            "locked": ["tool_profile"],
            "max_budget": 3.0,
        }

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return *tools* without ``talk``, plus the registry tools and the bootstrap tools."""
        return [tool for tool in tools if getattr(tool, "__name__", "") != "talk"] + [
            machine_add, machine_remove, machine_list,
            machine_bootstrap_ssh, machine_bootstrap_daemon, machine_setup_tunnel,
        ]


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
    """Return the URL *machine* is dialled at, with its ssh login when it has one.

    The login alone for a machine that gave no address when it was added.
    """
    if machine.ssh and machine.url:
        return f"{machine.address()} ({machine.url})"
    return machine.address()


def _with_specs(line: str, specs: object) -> str:
    """Return *line* followed by *specs* as text; alone when no part of them is known."""
    return f"{line}  {machine_specs.specs_text(specs)}".rstrip()


def _status(machine: Machine) -> str:
    """Return ``reachable`` and the specs of *machine*, or the reason its daemon cannot be used.

    The machine is asked for the owner of this one, whose registry
    this is: it tells its specs to its own owner alone, and one that
    does not let that owner in refuses the question.
    """
    try:
        pong = ping_machine(
            machine, specs=True, asker={"user": users.owner_now(), "isOwner": True},
        )
    except MachineError as exc:
        return str(exc)
    if "specs" in pong:
        return _with_specs("reachable", pong["specs"])
    if "user" in pong:
        return "reachable  specs untold (they are its owner's)"
    return "reachable  specs unknown (its daemon is older)"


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
        with ``specs unknown (its daemon is older)``.  Each machine
        is asked for the owner of this one: a machine that lets that
        owner in as somebody else is listed with ``specs untold (they
        are its owner's)``, one that does not let them in with its
        refusal.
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
