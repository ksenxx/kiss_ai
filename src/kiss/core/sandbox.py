# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The kernel sandbox around the programs of a guest, as the released code names it.

Where several users work on one machine, the programs of a guest run
under a kernel sandbox.  The sandbox itself is the private module
``multiuser.sandbox`` (:mod:`kiss.core.singularity`): where it is
installed it answers the calls of :func:`available`.  An installation
without it has one user, the owner, whose programs are not confined,
and this module holds the little the released code names: what the
programs of a guest may touch (:class:`Policy`) and whether this
machine can hold them to it (:func:`available`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kiss.core import singularity


@dataclass(frozen=True)
class Policy:
    """What the programs of one guest may touch.

    Attributes:
        home: ``HOME`` of the programs (``users/<slug>/home``).
        write: The trees they may read, write and execute in: the work
            folder (and the git common directory of a worktree), the
            task's scratch folder, ``home``.
        read: The trees they may read and execute in.
        tcp_ports: The TCP ports they may connect to.
        env: Their complete environment.
    """

    home: Path
    write: tuple[Path, ...]
    read: tuple[Path, ...]
    tcp_ports: tuple[int, ...]
    env: dict[str, str]


@singularity.takes_over("multiuser.sandbox")
def available() -> str:
    """Return ``''`` when this machine can enforce a :class:`Policy`, else why not.

    An installation with one user has no sandbox, so here the answer is
    always the reason: whoever asks before starting a guest's program
    starts none.  The private module answers with a self-test of the
    machine's kernel sandbox, run once per process.

    Returns:
        ``''`` or the reason, a sentence fit to show the guest.
    """
    return "this installation has no sandbox for a guest's programs"
