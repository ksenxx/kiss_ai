# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The guard on the connections made for a guest, as the released code names it.

Where several users work on one machine, a connection made for a guest
(by a program of the guest's, by the guest's browser, or by code of the
daemon that connects where the guest said) goes to public addresses
only.  The rule and the proxy that enforces it are the private module
``multiuser.guard_proxy`` (:mod:`kiss.core.singularity`): where it is
installed it answers the calls of the functions below.  An installation
without it has one user, the owner, who may connect anywhere: here no
target is refused, a guarded block runs as it is, and there is no proxy
to start.  The rule does not look at who calls (only
:func:`guarded_for_guest` does), so the released code asks for it, and
for the proxy, only where it works for a guest.  None of these bodies
answers a guest: called in a guest context where the private module is
missing, every function raises :class:`kiss.core.guest.Refused`
(:func:`kiss.core.singularity.takes_over`), and no connection is made.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

from kiss.core import singularity


@singularity.takes_over("multiuser.guard_proxy")
def refused(host: str, port: int) -> str:
    """Return ``''`` when a guest may connect to *host* at *port*, else why not.

    For code that is about to connect somewhere a guest named.  An
    installation with one user has no guest and holds nobody to the
    rule: here the answer is always ``''``.

    Args:
        host: A name or an address in any spelling, without brackets.
        port: The TCP port.

    Returns:
        ``''``, or a sentence that names the host and what is wrong with it.
    """
    return ""


@singularity.takes_over("multiuser.guard_proxy")
def start() -> int:
    """Start the proxy unless it runs, and return the loopback port it listens on.

    The proxy is the one way from a guest's programs and browser to the
    network.  An installation with one user has none to start.

    Raises:
        RuntimeError: The proxy did not come up; here always.
        OSError: It could not be started at all.
    """
    raise RuntimeError("this installation has no guard proxy for a guest's connections")


@singularity.takes_over("multiuser.guard_proxy")
@contextlib.contextmanager
def guarded() -> Iterator[None]:
    """Hold every connection the block makes to the rule of :func:`refused`.

    For code that connects, in a guest's name, to an address the guest
    chose: inside the block a connection that the rule refuses raises
    :class:`PermissionError` with the reason.  An installation with one
    user has no guest: here the block runs as it is.
    """
    yield


@singularity.takes_over("multiuser.guard_proxy")
@contextlib.contextmanager
def guarded_for_guest() -> Iterator[None]:
    """:func:`guarded` when the calling code runs for a guest; for the owner the block is as it is.

    What a connector or another client of the daemon wraps its connections in:
    the owner may name a server of the local network, a guest may not.
    """
    yield


@singularity.takes_over("multiuser.guard_proxy")
def guard_process() -> None:
    """Hold every connection this process makes from now on to the rule, for good.

    For a helper process that works for one guest.  An installation with
    one user starts no such helper: here nothing is done.
    """
