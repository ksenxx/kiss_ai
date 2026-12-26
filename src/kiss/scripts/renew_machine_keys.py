#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Give a machine that holds a copy of another machine's keys keys of its own.

The machines a machine is linked with know it by its key (``keys/`` of
the machine home, :mod:`kiss.core.machine_keys`).  A machine made from a
copy of another's disk has that machine's keys: to everybody else the
two are one machine, and whoever registers one of them loses the other.
When the copy then gets keys of its own, late and by hand, every machine
that knew it by the copied key keeps an entry that no longer answers
("the daemon that answered is not the machine that was registered").
This script gives the copy its own keys in the deploy that finds it,
before more machines learn the copied ones: ``./rsorcar`` runs it on the
remote, in the environment it has just built there (step 7c).

Usage::

    renew_machine_keys.py [--running] [renew|keep]

``keys.host`` in a machine home names the host its keys belong to,
without the domain: this script writes it whenever it leaves a home
whose keys are the host's own.  A home that names another host than the
one it is on came there with a copied disk, or the host was given
another name.  A machine cannot tell of itself which of the two, and
new keys for a machine that is no copy cut it off from every machine
that knows it.  So the keys are renewed on the word of the deploy
alone: ``renew``, which ``./rsorcar`` gives when it found the host that
the home names with the same keys (step 1d:
``src/kiss/scripts/machine_key_twin.py``), or when the user said so
(``SORCAR_RENEW_KEYS=1``).  ``keep`` is the user's word that the keys
are this host's own (``SORCAR_RENEW_KEYS=0``): they stay, and the home
names this host from then on.  Told neither, the script leaves a home
that names another host as it is, with a line that says so, and takes
a home that names no host yet for this host's.

``--running`` is for a home whose daemon is running (the deploy left
it to a task, or could not stop it): its keys stay as they are, a line
says so if they are to be renewed, and the home then goes on naming
what it names.

Renewing, with the daemon stopped: new keys are made in
``keys.renewed``.  What the old keys guard is carried over to them: the
stores of the guests (``UserStores.renew_keys`` of the private package,
in an installation that has it), then the API keys of the home
(:func:`kiss.core.key_store.renew`).  Then ``keys`` is renamed to
``keys.replaced-<UTC time>``, the home stops naming a host (``keys.host``
is removed), and ``keys.renewed`` is renamed to ``keys``; the guests'
stores are sealed again, to the new keys, and the home names this
host.  The old keys stay in that folder: what could not be carried over
(each such file is named in the output) opens with them alone.

A renewal that was cut short has left ``keys.renewed``, and what it
carried over does not open with the keys that are still in place.  The
next run on a home whose daemon is stopped finishes it, whatever the
home names and whatever the run is told: it takes the keys it finds in
``keys.renewed``, and leaves alone what they guard already.  One that
was cut between the two renames has left no ``keys``: all was carried
over by then, and the next run puts the keys of ``keys.renewed`` in
place.  One that was cut after them has left the new keys in a home
that names no host, which the next run takes for this host's: at no
time does a home name another host for keys that were made on this
one.  The API keys of the home are carried over last, so that a renewal
that ends at a guest's store leaves the owner's keys readable
meanwhile.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path

from kiss.agents.sorcar import machine_channel, machines
from kiss.core import key_store, pqc, singularity
from kiss.core.config import machine_home
from kiss.core.machine_keys import holding_keys, machine_keys, sync_folder, write_durably

HOST_FILE = "keys.host"
"""Basename, in a machine home, of the file that names the host the keys of the home belong to."""

SIGNING_KEY = "machine.sig.pub"
"""Basename, in a folder of machine keys, of the public key the machine is known by."""

STAGED = "keys.renewed"
"""Basename of the folder the new keys are in until they take the place of the old ones."""


def short(host: str) -> str:
    """Return the host name *host* without its domain, in lower case."""
    return host.strip().split(".")[0].lower()


def due(home: Path, order: str = "") -> str:
    """Return why the keys of the machine home *home* are to be renewed.

    Args:
        home: The machine home.
        order: ``renew`` or ``keep`` (see the module text); empty for
            neither.

    Returns:
        The reason, for the user; empty when the keys stay, and for a
        home that has no keys and none waiting in ``keys.renewed``: it
        makes its own.
    """
    if (home / STAGED).exists():
        return "an earlier renewal was cut short"
    if not (home / "keys" / "machine.kem").exists():
        return ""
    return "the deploy asked for new ones" if order == "renew" else ""


def owner(home: Path) -> str:
    """Return the other host that the machine home *home* names for its keys.

    Returns:
        Its name without the domain; empty for a home that names this
        host or none, and for a home without keys, which makes its own.
    """
    if not (home / "keys" / "machine.kem").exists():
        return ""
    try:
        recorded = short((home / HOST_FILE).read_text())
    except FileNotFoundError:
        return ""
    return "" if recorded == short(socket.gethostname()) else recorded


def renew(home: Path) -> tuple[Path | None, list[str]]:
    """Give the machine home *home* new keys, and carry over to them what the old ones guard.

    For a home whose daemon is stopped.  The steps, and what a renewal
    that was cut short leaves, are in the text of this module.

    Args:
        home: A machine home that has keys, or new ones waiting in
            ``keys.renewed``.

    Returns:
        The folder the old keys are kept in (the newest such folder of
        keys there is, for a home that had none in place, and ``None``
        without one), and what was not carried over to the new ones,
        each with why.

    Raises:
        kiss.core.pqc.Unavailable: This machine cannot make such keys.
        kiss.core.pqc.Tampered: A public key in ``keys/`` is not the
            one of its private seed.
        OSError: The keys, or a file they guard, cannot be read or
            written (a ``PermissionError`` for keys that are not this
            account's alone), or a daemon that is still running has a
            guest's store open (a ``TimeoutError``).  What was carried
            over before does not open until the next renewal has put
            the new keys in place.
    """
    keys, staged = home / "keys", home / STAGED
    old = machine_keys(keys, make=False) if (keys / "machine.kem").exists() else None
    new = machine_keys(staged)
    replaced = home.glob("keys.replaced-*")
    kept = max((folder for folder in replaced if (folder / SIGNING_KEY).exists()), default=None)
    left: list[str] = []
    user_store = singularity.module("multiuser.user_store")
    if old is not None:
        if user_store is not None:
            left += _told(user_store.UserStores(home).renew_keys(new), "was left as it is")
        left += filter(None, [key_store.renew(home, old, new)])
        kept = home / datetime.now(UTC).strftime("keys.replaced-%Y%m%dT%H%M%S.%fZ")
        os.rename(keys, kept)
    (home / HOST_FILE).unlink(missing_ok=True)
    os.rename(staged, keys)
    sync_folder(home)
    if user_store is not None:
        stores = user_store.UserStores(home)
        stores.recover()
        left += _told(stores.unsealed(), "is not sealed")
    return kept, left


def _told(stores: dict[str, str], what: str) -> list[str]:
    """Return one line for each of *stores*, which maps a guest's folder to why *what* is so."""
    return [f"the store of {name} {what}: {why}" for name, why in stores.items()]


def _fingerprint(keys: Path) -> str:
    """Return the fingerprint the list of machines shows for the machine keys in *keys*."""
    return machines.key_fingerprint(machine_channel.encoded((keys / SIGNING_KEY).read_bytes()))


def _report(home: Path, why: str, kept: Path | None, left: list[str]) -> list[str]:
    """Return what a renewal of the keys of *home* did, for the user, in lines.

    Args:
        home: The machine home, with the new keys in place.
        why: Why they were renewed (:func:`due`).
        kept: The folder the old keys are kept in; ``None`` without one.
        left: What was not carried over to the new keys, each with why.
    """
    had = (
        f"the ones it had ({_fingerprint(kept)}) are kept in {kept}: delete that folder once"
        " nothing is missing here"
        if kept
        else "it had none before"
    )
    return [
        f"The machine keys of this host were replaced by new ones: {why}.",
        f"The new keys have the fingerprint {_fingerprint(home / 'keys')}; {had}.",
        *(f"NOT carried over to the new keys: {reason}" for reason in left),
        "Machines that have this host registered know it by the keys it had and no longer"
        " reach it. /kssync on such a machine registers this host again where its entry has"
        " an ssh login, and says what to type for an entry that has none (/machine add,"
        " /machine remove). A machine on which this host took the place of the host those"
        " keys belong to has to add that host again.",
    ]


def settle(home: Path, order: str = "", running: bool = False) -> list[str]:
    """Renew the keys of *home* if they are to be renewed; record that they are this host's.

    One run at a time on a home (the lock of its keys,
    :func:`kiss.core.machine_keys.holding_keys`): two deploys of one host
    at once take their turns, so that neither renews the keys the other
    is renewing, nor writes ``keys.host`` while the other does
    (:func:`kiss.core.machine_keys.stage_durably` is for one writer); a
    process that wants the keys while none are in place waits for the
    new ones instead of making a pair of its own; and one that saves a
    key store (:func:`kiss.core.key_store.write`) puts it in place
    before the renewal, which carries it over, or after it, sealed to
    the new keys.

    Args:
        home: The machine home.
        order: As for :func:`due`.
        running: The daemon of the home is running: nothing is renewed,
            and a home whose keys are to be renewed is left as it is.

    Returns:
        What was done, or was not, for the user, in lines; none when
        the keys stay and are this host's own.

    Raises:
        kiss.core.pqc.Unavailable, kiss.core.pqc.Tampered, OSError: As
            :func:`renew`; a home whose keys are still the ones it had
            still names the host it named.
    """
    with holding_keys(home / "keys"):
        why = due(home, order)
        if why and running:
            return [
                "WARNING: the machine keys of this host are not replaced while kiss-web is running"
                f" ({why}): deploy again, the same way, when it can be restarted."
            ]
        if not why and order != "keep" and (other := owner(home)):
            return [
                f"WARNING: the machine keys of this host are those of the host {other}"
                f" ({HOST_FILE} in {home} says so) and stay as they are. Deploy with"
                " SORCAR_RENEW_KEYS=1 if this host was made from a copy of that host's disk (it"
                " gets keys of its own), or with SORCAR_RENEW_KEYS=0 if it is that host under a"
                " new name (it keeps them)."
            ]
        renewed = renew(home) if why else None
        write_durably(home / HOST_FILE, [short(socket.gethostname()).encode() + b"\n"])
        return _report(home, why, *renewed) if renewed else []


def main(argv: list[str] | None = None) -> int:
    """Run the command line (see the module text) on this process's machine home.

    Returns:
        The exit status: 1, with the reason on standard error, when
        the keys could not be renewed or the host not recorded.
    """
    parser = argparse.ArgumentParser(description="Give a copied machine home keys of its own.")
    parser.add_argument("--running", action="store_true", help="the daemon is left running")
    parser.add_argument("order", nargs="?", default="", choices=("", "renew", "keep"))
    args = parser.parse_args(argv)
    home = machine_home()
    try:
        lines = settle(home, args.order, args.running)
    except (OSError, ValueError, pqc.Unavailable) as error:
        print(f"The machine keys in {home}: {error}", file=sys.stderr)
        return 1
    print("".join(line + "\n" for line in lines), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
