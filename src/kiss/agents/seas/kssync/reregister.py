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

The machines that answer are then asked which of their own machines
they reach (:func:`mend_peers`): a machine that lost its entry of
another one refuses that one's links while both answer this machine,
so this machine gives it the other's card, as an add would have.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from typing import Any

from kiss.agents.sorcar.machines import (
    Machine,
    MachineError,
    MachineLink,
    add_and_introduce,
    added_summary,
    card_of,
    link_for,
    link_status,
    load_machines,
    machine_status,
)
from kiss.core.tool_interrupt import call_without_injection
from kiss.server import users

DIALS_AT_ONCE = 16
"""How many machines are dialled at the same time."""

STOP_POLL_SECONDS = 0.1
"""How long one slice of a wait for the dials or the listings is: a Stop is raised between two."""

LISTING_SECONDS = 60.0
"""How long a machine is given to dial its own machines and list them (``getMachines``)."""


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

    Then the machines that answered are asked which machines they
    reach, and each one that lost its entry of another one is given
    that one's card (:func:`mend_peers`).

    Returns:
        A line saying how many machines were dialled and how many
        answered, then two lines for each one that did not: why it
        did not answer, and (indented) its outcome
        (:func:`reregister`), then the lines of :func:`mend_peers`.
        One line saying so when no machine is registered.
    """
    machines = load_machines()
    if not machines:
        return "No machine is registered (`/machine add user@host`); nothing to dial."
    statuses = _dial_all(machines)
    dialled = list(zip(machines, statuses, strict=True))
    silent = [(machine, status) for machine, status in dialled if status != "reachable"]
    head = (
        f"Dialled {len(machines)} registered machine(s): {len(machines) - len(silent)} answered, "
        f"{len(silent)} did not."
    )
    silent.sort(key=_has_no_login)
    lines = [head, *(reregister(machine, status, dialled) for machine, status in silent)]
    # The dial of an entry without a key gave it one, and a registration above may have
    # taken an entry away: the machines are asked through the entries the registry has now.
    # They are the ones dialled first (*statuses*): *dialled* has grown by the entries
    # that a registration dialled since.
    registered = {machine.name: machine for machine in load_machines()}
    answered = [
        registered[machine.name]
        for machine, status in zip(machines, statuses, strict=True)
        if status == "reachable" and machine.name in registered
    ]
    return "\n".join(lines + mend_peers(answered))


def _dial_all(machines: list[Machine]) -> list[str]:
    """Dial *machines*, at most :data:`DIALS_AT_ONCE` at a time; their statuses in order.

    A Stop does not wait for the dials under way (:func:`_each`).  They are called
    off, each on the link that was made for it here
    (:meth:`~kiss.agents.sorcar.machines.MachineLink.call_off`, which does nothing to a
    dial that has ended): a dial then ends on its own within its timeouts, and one that
    enrols its entry (an entry that an older version wrote) does not register the
    enrolment after this tool has ended; the entry's next dial enrols it.  Nor does the
    dial of a machine that answered and took the cards queued for it go on to dial the
    machines of those cards.  A registry write that a dial had already started
    finishes, as that method says.
    """
    links = [MachineLink(machine) for machine in machines]
    return _each(link_status, links, links)


def _each[Item, Result](
    call: Callable[[Item], Result], items: list[Item], links: list[MachineLink]
) -> list[Result]:
    """Run *call* on each item, at most :data:`DIALS_AT_ONCE` at a time; the results in order.

    A Stop is an exception raised in this thread, between two calls and never inside
    a blocking one: the calls are waited for in slices, and each submission and slice
    runs without injection, as a Stop landing inside one left a lock of the pool or of
    a future held.  On the way out the calls not started are cancelled and those under
    way are not waited for: joined, they kept a Stop waiting for the slowest.  The
    ones on *links*, which the caller made for them, are called off instead
    (:func:`_give_up`); a call on a link that others use as well ends on its own,
    within the timeout of its request.
    """
    pool = ThreadPoolExecutor(max_workers=min(len(items), DIALS_AT_ONCE))
    calls: list[Future[Result]] = []
    try:
        for item in items:
            calls.append(call_without_injection(pool.submit, call, item))
        while call_without_injection(wait, calls, timeout=STOP_POLL_SECONDS).not_done:
            pass
    finally:
        call_without_injection(_give_up, pool, links)
    return [done.result() for done in calls]


def _give_up(pool: ThreadPoolExecutor, links: list[MachineLink]) -> None:
    """Cancel the calls of *pool* that have not started and call off the ones on *links*.

    One call, for :func:`~kiss.core.tool_interrupt.call_without_injection`: a second Stop
    then lands after the last link is called off, not between two of them.
    """
    pool.shutdown(wait=False, cancel_futures=True)
    for link in links:
        link.call_off()


def _status(machine: Machine, dialled: list[tuple[Machine, str]]) -> str:
    """What the dial of *machine* returned in *dialled*; else dial it and add it there."""
    for known, status in dialled:
        if known == machine:
            return status
    status = machine_status(machine)
    dialled.append((machine, status))
    return status


def _has_no_login(silent: tuple[Machine, str]) -> bool:
    """Sort key of a machine that did not answer: those with an ssh login come first."""
    return not silent[0].ssh


def reregister(
    machine: Machine, status: str, dialled: list[tuple[Machine, str]] | None = None
) -> str:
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
        dialled: The entries this run dialled, each with what its dial returned;
            an entry that is not among them is dialled once and added.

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
        outcome = _without_login(machine, registered, [] if dialled is None else dialled)
    else:
        outcome = _over_ssh(machine, registered)
    return f"{status}\n  {outcome}"


def _without_login(
    machine: Machine, registered: list[Machine], dialled: list[tuple[Machine, str]]
) -> str:
    """Return the outcome of *machine*, whose entry has no ssh login to register it again over.

    Another entry of *registered* that answers at the address of this
    one is the machine that is dialled there, so this entry is what
    an older registration of that machine left behind: a machine that
    was rebuilt has a new key, and the registry, which knows a
    machine by its key, keeps both entries.  Removing one is the
    user's to decide.  Only an entry with a key is dialled for this:
    one that an older version wrote is enrolled by its dial, and
    answers at whatever address its daemon names then.  An entry that *dialled*
    holds as it is now is not dialled again: each entry without a login at one
    address redialled all the others there, one after the other.
    """
    for other in registered:
        if (
            other != machine and other.key and machine.url and other.url == machine.url
            and _status(other, dialled) == "reachable"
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

    As ``/machine add <name> <login>`` does, in the name of this
    machine's owner, except that no user of this machine
    is sent (nobody asked for the users of that machine to change)
    and that the machine takes the place of its registration only
    once it answered at its address, and only while the registry
    holds that registration as the add found it.  An add
    that raises says why it stopped, not how it left the machine (the
    registry may be written by then), so the machine is dialled once
    more, as the registry holds it.
    """
    try:
        added = add_and_introduce(
            machine.name, machine.ssh, owner=users.owner(), in_place_of=machine,
        )
    except (MachineError, OSError) as exc:
        now = [other for other in load_machines() if other.name == machine.name]
        if now and machine_status(now[0]) == "reachable":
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


def mend_peers(answered: list[Machine]) -> list[str]:
    """Ask the machines that *answered* which machines they reach; mend the one-sided entries.

    A machine A that has B registered while B has no entry of A is
    refused by B (``this machine is not registered there``) though
    both answer this machine: B lost its entry of A, or somebody took
    it away and A was not told.  As a machine that forgot this one is
    registered again over its login (:func:`reregister`), B is given
    A's card as this machine has it registered (``machineIntroduce``),
    what an add of A would have sent B.  The machines are matched by
    the fingerprints of their keys, not by the names each one gave
    the others.

    Only a machine that A cannot reach is given A's card: B's list
    leaves out the machines that refuse B's owner (a machine of
    another user, :func:`~kiss.server.sidebar_panels.machines_listing`),
    so a machine missing from it may be registered there all the
    same.  B says which cards it registered; one that it had already
    is no mend.  A machine whose card was offered, taken or not, lists
    its machines once more, and what it cannot reach then is reported:
    a card that B registered does not make A reach B when A's entry of
    B has an address that B left.

    Every machine is asked in the name of this machine's owner, as a
    registration is (:func:`reregister`): a machine lists its registry
    to its own owner.  The card names no user (:func:`_introduce`).

    Args:
        answered: The registered machines that answered their dial.

    Returns:
        One line per machine that could not list its machines, one per
        card given or not taken (:func:`_introduce`), then one per
        machine that a machine of *answered* cannot reach at its
        address, with its reason; none when every machine reaches
        every one it has registered.  An entry without an address (a
        machine whose daemon did not run when it was added) links out
        and is not dialled, and no line names it; neither does one
        name an entry that was not dialled yet or one that refuses
        the owner of the machine that lists it.
    """
    listed, lines = _listings(answered)
    knows = {fp: {row["fingerprint"] for row in rows} for fp, (_machine, rows) in listed.items()}
    offered: dict[str, Machine] = {}
    for fp, (machine, rows) in listed.items():
        for row in rows:
            other = row["fingerprint"]
            if row["status"] == "unreachable" and other in knows and fp not in knows[other]:
                line = _introduce(machine, listed[other][0])
                offered[fp] = machine
                if line:
                    lines.append(line)
    again, failed = _listings(list(offered.values()))
    lines.extend(failed)
    for fp in offered:
        if fp in again:
            listed[fp] = again[fp]
        else:
            del listed[fp]
    for machine, rows in listed.values():
        lines.extend(
            f"{machine.name} cannot reach its machine {row['name']} "
            f"({row['address']}): {row['error']}"
            for row in rows
            if row["status"] == "unreachable" and row["address"]
        )
    return lines


def _listings(
    machines: list[Machine],
) -> tuple[dict[str, tuple[Machine, list[dict[str, Any]]]], list[str]]:
    """Ask each of *machines*, all at once, which machines it has registered.

    A Stop does not wait for the answers (:func:`_each`).  A machine is asked on
    its cached link, which is not called off: the request under way ends on its
    own, within :data:`LISTING_SECONDS`.

    Returns:
        Each machine that listed them with its rows (:func:`_listing`),
        by the fingerprint of its key, and one line per machine that
        did not.
    """
    if not machines:
        return {}, []
    listings = _each(_listing, machines, [])
    listed: dict[str, tuple[Machine, list[dict[str, Any]]]] = {}
    lines = []
    for machine, listing in zip(machines, listings, strict=True):
        if isinstance(listing, str):
            lines.append(f"{machine.name} could not list the machines it reaches: {listing}")
        else:
            listed[machine.fingerprint()] = (machine, listing)
    return listed, lines


def _listing(machine: Machine) -> list[dict[str, Any]] | str:
    """Return the rows of the machines registered on *machine*, each dialled from there.

    Asked in the name of this machine's owner, as that owner's
    Machines panel asks: a command that names no user is the asking
    daemon's own there, and is listed nothing of the registry.

    Returns:
        The rows of its Machines panel but its own (``name``,
        ``address``, ``fingerprint``, ``status``, ``error``), or why
        it did not list them.
    """
    try:
        reply = link_for(machine).request(
            {"type": "getMachines", "refresh": True, "user": users.owner(), "isOwner": True},
            "machines", LISTING_SECONDS,
        )
    except MachineError as exc:
        return str(exc)
    return [row for row in reply["machines"] if not row["local"]]


def _introduce(machine: Machine, to: Machine) -> str:
    """Give *to* the card of *machine*, which has *to* registered; return the outcome line.

    The line is empty when *to* had *machine* registered already.
    Once *to* registered it, *machine* is given the card of *to*, which it
    has registered already: a machine named once more dials it anew
    (:func:`~kiss.agents.sorcar.machines.register_cards`) instead of
    answering with the refusal it got, for the back-off that the
    refusal started.  A failure of that second card leaves the
    back-off to end by itself.

    Both cards are this daemon's own business with the other machine
    and name no user, as the cards of an add do
    (:func:`~kiss.agents.sorcar.machines.add_and_introduce`): a
    machine takes them from any machine it has registered, whoever
    owns it.
    """
    try:
        reply = link_for(to).request(
            {"type": "machineIntroduce", "cards": [card_of(machine)]}, "machineIntroduced",
        )
    except MachineError as exc:
        return f"{to.name} lists no entry of {machine.name}, and did not take its card: {exc}"
    if reply.get("error"):
        return (
            f"{to.name} lists no entry of {machine.name}, and refused its card: {reply['error']}"
        )
    if not reply["added"]:
        return ""
    with suppress(MachineError):
        link_for(machine).request(
            {"type": "machineIntroduce", "cards": [card_of(to)]}, "machineIntroduced",
        )
    return (
        f"{to.name} had no entry of {machine.name}, which has it registered: INTRODUCED "
        f"{machine.name} to it, as {', '.join(reply['added'])}."
    )
