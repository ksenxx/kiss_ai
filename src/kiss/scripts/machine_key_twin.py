#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Look for the machine keys of the target of a deploy on another host.

A machine made from a copy of another machine's disk has that machine's
keys (``~/.kiss/keys``), and the two are one machine to every machine
they are linked with.  ``./rsorcar`` asks this script, on the deploying
machine (step 1d), whether the keys of the remote are its own; a copy
then gets keys of its own (``src/kiss/scripts/renew_machine_keys.py``,
which also explains what goes wrong otherwise).

Usage::

    machine_key_twin.py user@host

Two things are known of the keys of *user@host*.  Its KISS home may
name the host they belong to: ``keys.host`` there, which
``renew_machine_keys.py`` writes.  And another host may hold the same
key, where this machine knows keys: its own (``keys/machine.sig.pub``
of its KISS home, ``$KISS_HOME`` or ``~/.kiss``), called ``this
machine``, and those of the machines it has registered
(``machines.json`` there), called by their name and login.  Two logins
are one host when their hosts have one name, the domain aside.  The
registry has the key a machine had when it was registered, so a
machine that is registered with the key of the target is asked over
ssh for its host name and the key it has now, and holds the key when
that is still the one.  A registered machine with the login given here
is the target itself and is not asked; one that does not answer, or
answers with the key and no host name, is taken for a holder on a host
of a name nobody knows; one that has no login is passed over.

What follows from the two is one line on standard output, or none, and
the exit status:

* 0: the keys are the target's own as far as this machine can tell.
  Nobody else holds them, or its home says that they are its own: the
  other holder is the copy then, and the line says so.
* 4 (:data:`COPY`): the target holds a copy.  Its home names another
  host, and that host holds the keys.  The deploy gives the target new
  ones.
* 3 (:data:`UNDECIDED`): the user has to say, and the line says how
  (``SORCAR_RENEW_KEYS`` of ``./rsorcar``).  The home of the target
  names no host and another host holds its keys: one of the two is a
  copy, and nothing says which.  Or it names another host, which was
  not found with the keys: the target is a copy of that host's disk, or
  it is that host under a new name.  New keys for a machine that is no
  copy would cut it off from every machine that knows it.
* 1, with the reason on standard error: the target does not answer or
  does not say which host it is, or the registry of this machine cannot
  be read.

Only the standard library is used: the script runs under the
``python3`` of the deploying machine, as ``./rsorcar`` does.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

IDENTITY = (
    """sh -c 'echo "host=$(uname -n)";"""
    """ echo "recorded=$(cat "$HOME/.kiss/keys.host" 2>/dev/null)";"""
    """ echo "key=$(base64 2>/dev/null < "$HOME/.kiss/keys/machine.sig.pub" | tr -d "\\n")"'"""
)
"""The command a machine answers with its host name, the host its KISS home names for its
keys, and its public signing key; the last two are empty for a home without them."""

UNDECIDED = 3
"""The exit status when the user has to say whether the target holds a copy of its keys."""

COPY = 4
"""The exit status when the target's home names another host and that host holds its keys."""


def short(host: str) -> str:
    """Return the host name *host* without its domain, in lower case."""
    return host.strip().split(".")[0].lower()


def identity(destination: list[str], timeout: float = 60.0) -> tuple[str, str, str]:
    """Return the host name of a machine, the host its KISS home names for its keys, and its key.

    Args:
        destination: The arguments of ``ssh`` that name the machine.
        timeout: Seconds the answer is waited for.  ``ConnectTimeout``
            bounds only the connect: a machine that takes the login and
            then stalls would hold the deploy for good.

    Returns:
        The three as the machine said them; one it did not say is
        empty.

    Raises:
        OSError: The machine did not answer (the reason is the last
            line ``ssh`` wrote), or not within *timeout* seconds.
    """
    try:
        done = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=15", *destination, IDENTITY],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise OSError(f"no answer over ssh within {timeout:g}s") from None
    if done.returncode:
        why = (done.stderr.strip() or "it gave no reason").splitlines()[-1]
        raise OSError(f"no answer over ssh (exit {done.returncode}): {why}")
    answer = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    return answer.get("host", ""), answer.get("recorded", ""), answer.get("key", "")


def login(ssh: str) -> list[str]:
    """Return the arguments of ``ssh`` for *ssh*, the login of a registered machine.

    Args:
        ssh: ``user@host`` or ``user@host:port``, as the registry holds it.
    """
    parts = urlsplit("ssh://" + ssh)
    host = parts.hostname or ""
    port = ["-p", str(parts.port)] if parts.port else []
    return [*port, "-o", "BatchMode=yes", f"{parts.username}@{host}" if parts.username else host]


def registered(home: Path) -> list[dict[str, object]]:
    """Return the entries of the machines registered in the KISS home *home*; none without a file.

    Raises:
        OSError: The registry cannot be read.
        ValueError: It is not a JSON document.
    """
    try:
        registry = json.loads((home / "machines.json").read_text())
    except FileNotFoundError:
        return []
    listed = registry.get("machines") if isinstance(registry, dict) else None
    return [item for item in listed if isinstance(item, dict)] if isinstance(listed, list) else []


def holders(target: str, host: str, key: str, home: Path) -> list[tuple[str, str]]:
    """Return who holds *key*, the key of *target*, on another host than *host*.

    Args:
        target: The login of the machine a deploy targets, as ``ssh`` takes it.
        host: The host name *target* answered with.
        key: Its public signing key, as base64 text.
        home: The KISS home of this machine.

    Returns:
        What to call each holder (``this machine``, or the name and
        login of a registered machine) and its host name.  That is
        empty for a machine that is registered with *key* and did not
        answer (standard error has why), or answered with *key* and
        no host name.

    Raises:
        OSError: The registry cannot be read.
        ValueError: It is not a JSON document.
    """
    found: list[tuple[str, str]] = []
    try:
        own = base64.b64encode((home / "keys" / "machine.sig.pub").read_bytes()).decode()
    except FileNotFoundError:
        own = ""
    if key == own and short(socket.gethostname()) != short(host):
        found.append(("this machine", socket.gethostname()))
    for machine in registered(home):
        ssh = str(machine.get("ssh", ""))
        if machine.get("key") != key or ssh in ("", target):
            continue
        name = f"{machine.get('name', ssh)} ({ssh})"
        try:
            other, _, held = identity(login(ssh))
        except OSError as error:
            print(
                f"{name} is registered with the key of {target}, and what it has now is not"
                f" known: {error}",
                file=sys.stderr,
            )
            other, held = "", key
        if held == key and short(other) != short(host):
            found.append((name, other))
    return found


def verdict(
    target: str, host: str, recorded: str, others: list[tuple[str, str]]
) -> tuple[int, str]:
    """Return the exit status and the line that follow from what is known of the keys of *target*.

    Args:
        target: The login of the machine a deploy targets.
        host: Its host name.
        recorded: The host its KISS home names for its keys; empty for none.
        others: Who else holds its key (:func:`holders`).

    Returns:
        0, :data:`COPY` or :data:`UNDECIDED` (see the module text), and
        what the user is told; empty when the keys are the target's
        own and nobody else is known to hold them.
    """
    here, owner = short(host), short(recorded)
    if owner == here:
        copies = [name for name, other in others if other]
        return 0, (
            f"{copies[0]} has the machine keys of {target}, which are its own (~/.kiss/keys.host"
            f" there says so): {copies[0]} holds a copy and needs keys of its own, which a deploy"
            " to it with SORCAR_RENEW_KEYS=1 gives it."
        ) if copies else ""
    if not owner:
        if not others:
            return 0, ""
        name, other = others[0]
        unless = "" if other else (
            " (unless they are one host, or it has other keys by now: it did not say)"
        )
        return UNDECIDED, (
            f"{target} has the same machine keys as {name}, and nothing on it says whose they"
            f" are: one of the two was made from a copy of the other's disk{unless}. Deploy"
            f" again with SORCAR_RENEW_KEYS=1 if {target} is the copy (it gets keys of its own),"
            " or with SORCAR_RENEW_KEYS=0 if its keys are its own (it keeps them, and the copy"
            " needs a deploy with SORCAR_RENEW_KEYS=1)."
        )
    if owners := [name for name, other in others if short(other) == owner]:
        return COPY, (
            f"{target} has the machine keys of the host {owner} (~/.kiss/keys.host there says"
            f" so), and {owners[0]} is that host and holds them: {target} holds a copy and gets"
            " keys of its own."
        )
    return UNDECIDED, (
        f"{target} is the host {here}, and its machine keys are those of the host {owner}"
        " (~/.kiss/keys.host there says so). Deploy again with SORCAR_RENEW_KEYS=1 if it was"
        " made from a copy of that host's disk (it gets keys of its own), or with"
        " SORCAR_RENEW_KEYS=0 if it is that host under a new name (it keeps them)."
    )


def main(argv: list[str] | None = None) -> int:
    """Run the command line (see the module text); return the exit status."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: machine_key_twin.py user@host", file=sys.stderr)
        return 2
    target = args[0]
    home = Path(os.environ.get("KISS_HOME") or Path.home() / ".kiss")
    try:
        host, recorded, key = identity([target])
        if not host:
            raise OSError(f"the answer of {target} names no host")
        if not key:  # a home without keys makes its own, whatever it names
            return 0
        others = holders(target, host, key, home)
    except (OSError, ValueError) as error:
        print(f"The machine keys of {target} could not be compared: {error}", file=sys.stderr)
        return 1
    status, line = verdict(target, host, recorded, others)
    if line:
        print(line)
    return status


if __name__ == "__main__":
    sys.exit(main())
