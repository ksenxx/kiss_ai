# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What a daemon does with the enrolment request of a machine that adds it.

A machine that adds this one sends one request
(:func:`~kiss.agents.sorcar.machines.enrol_request`): its own card, the
cards of the machines registered there, and the e-mail addresses of its
users with the provider that vouches for each.  :func:`admit` carries it
out: the machines go into the registry of
:mod:`kiss.agents.sorcar.machines`, and the daemon is asked to let the
users in.  Who may sign in to this machine is the daemon's to say,
which is why the admission lives in the server layer and not beside
the registry.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kiss.agents.sorcar import machines
from kiss.server import users


def admit(
    request: object,
    let_in: Callable[[list[Any], object, object], tuple[list[str], list[str]]],
    signer: str = "",
) -> dict[str, Any]:
    """Carry out another machine's enrolment *request* on this machine; return the reply.

    What a daemon does with the request of a machine that adds it,
    whichever way the request came (the sealed link of a machine that
    proved the remote password, or the inbox of this account,
    :mod:`kiss.agents.sorcar.machine_inbox`): it registers the adding
    machine and every peer of the request it does not know
    (:func:`~kiss.agents.sorcar.machines.register_cards`; the adding
    machine's URL and pin are renewed when it is known, and none is
    registered when the registry has no room for all of them), and
    has the daemon let every user of the request sign in (*let_in*).

    Args:
        request: ``{"card", "peers", "users", "owner", "providers"}``
            (:func:`~kiss.agents.sorcar.machines.enrol_request`); a
            machine from before the providers were told apart sends no
            ``providers``.
        let_in: Lets the users of the request sign in to this machine:
            called with their addresses, the address of the adding
            machine's owner and the request's ``providers`` as they
            came (who vouches for each address there; the daemon
            checks them), it returns the addresses it added and
            ``"address: reason"`` for each one it did not
            (``RemoteAccessServer._let_in``).
        signer: The public key (base64 text) that signed the handshake
            of the link the request came through: the request's own
            card must name that key, or the machine that proved the
            password could renew the address and the pin of another
            one registered here.  Empty for a request from the inbox
            of this account, which no key signed.

    Returns:
        ``card`` (:func:`~kiss.agents.sorcar.machines.own_card`),
        ``tunnel``, ``port`` and ``cert``
        (:func:`~kiss.agents.sorcar.machines.own_address`),
        ``machines`` (the names the new machines got here), ``peers``
        (the cards of the other machines with a key that are
        registered here, the ones that the request added apart: an
        adding machine that is not registering this one again in
        place of its entry adds the ones it lacks, when it has room
        for them, and asks this one to tell them its own,
        ``machineIntroduce`` with ``spread``), ``users`` (the
        addresses added) and ``refused`` (``"address: reason"`` for
        each one not added).

    Raises:
        kiss.agents.sorcar.machines.MachineError: The request is
            malformed, its own card names another key than *signer*
            or the registry is full (nothing changed), this machine
            has no usable key, or the registry is busy.
    """
    if not isinstance(request, dict):
        raise machines.MachineError("the enrolment request is not an object")
    peers, emails = request.get("peers", []), request.get("users", [])
    if not isinstance(peers, list) or not isinstance(emails, list):
        raise machines.MachineError("the enrolment request lists no machines or no users")
    if len(peers) > machines.MAX_CARDS or len(emails) > users.MAX_ALLOWED_USERS + 1:
        raise machines.MachineError("the enrolment request lists too many machines or users")
    adder = machines.checked_card(request.get("card"))
    if signer and adder["key"] != signer:
        raise machines.MachineError(
            "the enrolment request is for another machine than the one that signed the link"
        )
    names = machines.register_cards(peers, sender=adder)
    # Read once the request is registered: of two machines that add this one at
    # the same time, the second is named the first.  An entry without a key (an
    # older version's) has no card to give.
    others = [
        machine for machine in machines.load_machines()
        if machine.key not in ("", adder["key"]) and machine.name not in names
    ]
    added, refused = let_in(emails, request.get("owner"), request.get("providers"))
    address = machines.own_address()
    return {
        "card": machines.own_card(), "tunnel": address["tunnel"], "port": address["port"],
        "cert": address["cert"], "machines": names,
        "peers": [machines.card_of(machine) for machine in others],
        "users": added, "refused": refused,
    }
