# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The first step of ``/kssync``: register again the machines that no longer answer.

``/sync`` reaches a registered machine at the URL of its registry entry:
``https://host:port``, or the machine's tunnel URL at the KISS relay
(``https://<name>.projectberkeley.ai``).  An entry goes stale while the
machine itself is fine: the machine signed in to the relay again under
another name, it was rebuilt and has a new key and certificate, or it
no longer has this machine registered.  Every link to it then fails
(``tlsv1 unrecognized name``, ``certificate verify failed``, ``this
machine is not registered there``) until somebody types ``/machine
add`` for it again.

:func:`reregister_machines` does that before the sync starts.  It dials
every registered machine and adds again, over its ssh login, each one
that does not answer: the machine's daemon registers this machine once
more and says which key it has and where it is dialled now.  The
registry takes that entry only when the machine answers there, and
only in place of the entry that did not answer, with the pin that the
add finds beside it when it starts (``in_place_of`` of
:func:`~kiss.agents.sorcar.machines.add_and_introduce`): a machine that
is merely restarting keeps the entry that will work again, an entry
that somebody removed or changed since its dial is left to them, and
so is a machine that somebody registers anew while the add is under
way.

Two things are the user's to decide, and the report gives the command
for each.  An entry without an ssh login (the machine was added by its
URL, or introduced by another machine) cannot be registered again from
here, since that takes the machine's remote password; when another
entry, one with a key, answers at its address, it is what an older
registration of that machine left behind, and ``/machine remove``
takes it away.  And ``ssh`` refuses a machine whose host key changed,
as one that was rebuilt: its old key is forgotten with ``ssh-keygen
-R`` first.

What the report says of a machine is what a dial found, not what an
error implies: an add that raises may have registered the machine all
the same, so the machine is dialled once more after one.

One entry changes without an answer all the same: the entry that an
older version wrote, which has no key yet, is enrolled by its dial
here as by every dial of it
(:meth:`~kiss.agents.sorcar.machines.MachineLink._with_key`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from kiss.agents.sorcar.machines import (
    Machine,
    MachineError,
    add_and_introduce,
    added_summary,
    load_machines,
    machine_status,
)

DIALS_AT_ONCE = 16
"""How many machines are dialled at the same time."""


def reregister_machines() -> str:
    """Dial every registered machine and register again the ones that no longer answer.

    The machines are dialled at their registered addresses, at most
    :data:`DIALS_AT_ONCE` at a time.  One that answers is left as it
    is.  The others are registered again, one after the other
    (:func:`reregister`), those with an ssh login first: a machine
    that is registered again takes with it every other entry of its
    key, which is then reported as gone instead of as unreachable.
    What fails for one machine is that machine's line and stops
    nothing for the others.

    Returns:
        A line saying how many machines were dialled and how many
        answered, then two lines for each one that did not: why it
        did not answer, and (indented) its outcome
        (:func:`reregister`).  One line saying so when no machine is
        registered.
    """
    machines = load_machines()
    if not machines:
        return "No machine is registered (`/machine add user@host`); nothing to dial."
    with ThreadPoolExecutor(max_workers=min(len(machines), DIALS_AT_ONCE)) as pool:
        statuses = list(pool.map(_dial, machines))
    silent = [
        (machine, status)
        for machine, status in zip(machines, statuses, strict=True)
        if status != "reachable"
    ]
    head = (
        f"Dialled {len(machines)} registered machine(s): {len(machines) - len(silent)} answered, "
        f"{len(silent)} did not."
    )
    silent.sort(key=_has_no_login)
    return "\n".join([head, *(reregister(machine, status) for machine, status in silent)])


def _dial(machine: Machine) -> str:
    """Return ``"reachable"`` or why *machine* does not answer at its registered address.

    The dial of an entry that an older version wrote enrols it, which
    writes the registry: an ``OSError`` of that write (another writer
    holds the lock of the hosts file, the disk is full) is the reason
    then, and the other machines are dialled all the same.
    """
    try:
        return machine_status(machine)
    except OSError as exc:
        return f"{machine.name} ({machine.address()}) could not be dialled: {exc}"


def _has_no_login(silent: tuple[Machine, str]) -> bool:
    """Sort key of a machine that did not answer: those with an ssh login come first."""
    return not silent[0].ssh


def reregister(machine: Machine, status: str) -> str:
    """Register again *machine*, which did not answer, and return its two report lines.

    An entry that went or changed since its dial is left as it is:
    the registry keeps one entry per key, so the other entry of a
    machine that was just registered again went with that
    registration; the dial enrolled an entry that an older version
    wrote; or somebody removed the machine or registered it anew.  An
    entry without an ssh login is not registered again either
    (:func:`_without_login`); the others are, over that login
    (:func:`_over_ssh`).

    Args:
        machine: The registry entry of a machine that did not answer,
            as it was dialled.
        status: Why it did not (:func:`~kiss.agents.sorcar.machines.machine_status`).

    Returns:
        *status*, then the indented outcome, which starts with
        ``REGISTERED AGAIN`` (and says what the registration did),
        ``ANSWERS AGAIN`` (the attempt to register it raised, and the
        machine answers all the same), ``STILL UNREACHABLE`` (and why,
        with the command to type where one helps: an entry without a
        login, a changed ssh host key) or ``NO LONGER REGISTERED AS IT
        WAS DIALLED``.
    """
    registered = load_machines()
    if machine not in registered:
        outcome = (
            "NO LONGER REGISTERED AS IT WAS DIALLED: its entry went or changed meanwhile and is "
            "left as it is (the other entry of a machine that is registered again goes with "
            "that registration; an entry that an older version wrote is enrolled by its dial)."
        )
    elif not machine.ssh:
        outcome = _without_login(machine, registered)
    else:
        outcome = _over_ssh(machine, registered)
    return f"{status}\n  {outcome}"


def _without_login(machine: Machine, registered: list[Machine]) -> str:
    """Return the outcome of *machine*, whose entry has no ssh login to register it again over.

    Another entry of *registered* that answers at the address of this
    one is the machine that is dialled there, so this entry is what
    an older registration of that machine left behind: a machine that
    was rebuilt has a new key, and the registry, which knows a
    machine by its key, keeps both entries.  Removing one is the
    user's to decide.  Only an entry with a key is dialled for this:
    one that an older version wrote is enrolled by its dial, and
    answers at whatever address its daemon names then.
    """
    for other in registered:
        if (
            other != machine and other.key and other.url == machine.url
            and _dial(other) == "reachable"
        ):
            return (
                f"STILL UNREACHABLE: {other.name} answers at its address {machine.url}, so this "
                "entry is what an older registration of that machine left behind. Type "
                f"`/machine remove {machine.name}`."
            )
    return (
        "STILL UNREACHABLE: its entry has no ssh login to register it again over. Type "
        f"`/machine add {machine.name} <user@host>` or `/machine add {machine.name} "
        f"<its https URL> <its remote password>`, or `/machine remove {machine.name}` "
        "when the machine is gone."
    )


def _over_ssh(machine: Machine, registered: list[Machine]) -> str:
    """Register *machine* again over its ssh login and return the outcome.

    As ``/machine add <name> <login>`` does, except that no user of
    this machine is sent (nobody asked for the users of that machine
    to change) and that the machine takes the place of its
    registration only once it answered at its address, and only while
    the registry holds that registration as the add found it.  An add
    that raises says why it stopped, not how it left the machine (the
    registry may be written by then), so the machine is dialled once
    more, as the registry holds it.
    """
    try:
        added = add_and_introduce(machine.name, machine.ssh, in_place_of=machine)
    except (MachineError, OSError) as exc:
        now = [other for other in load_machines() if other.name == machine.name]
        if now and _dial(now[0]) == "reachable":
            return (
                "ANSWERS AGAIN, though the attempt to register it again over ssh "
                f"{machine.ssh} said: {exc}"
            )
        return (
            f"STILL UNREACHABLE after an attempt to register it again over ssh {machine.ssh}: "
            f"{exc}"
        )
    twins = [
        other.name for other in registered
        if other.name != machine.name and other.key == added.machine.key
    ]
    went = f" Its other entry {', '.join(twins)} went with it." if twins else ""
    return f"REGISTERED AGAIN over ssh {machine.ssh}: {added_summary(added)}{went}"
