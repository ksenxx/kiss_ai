# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Files of a work folder that would choose a program for whoever works there.

A task acts on some files of its work folder without being asked: a
project's MCP config names programs that are started and addresses that
are connected to, a program that is started in the folder takes code
and settings from it (:mod:`kiss.agents.sorcar.mcp_servers`), the
Python of its environment is run for the task's settings
(:mod:`kiss.agents.sorcar.project_interpreter`), and the project's
skills are given to the task's model as the caller's own, which choose
the programs the model runs (:mod:`kiss.agents.sorcar.skills`).  Where
several users work on one machine (the private package,
:mod:`kiss.core.singularity`) they are all one OS account: a file that
another user can write would choose the program for the caller.  The
code that acts on such a file asks :func:`others_write` first, and once
more when it has read the file, for a folder that was handed on
meanwhile; it says :data:`OTHERS_WRITE` of the folder where it does not
act.  A machine of one user has nobody else: the answer is no, and
nothing is read for it.
"""

from __future__ import annotations

import os

from kiss.core import guest, singularity

OTHERS_WRITE = "{folder} can be written by other users of this machine, or could be before"
"""What a refusal says of the folder, as the refusals of the daemon's git do."""
LINKED = "where its link leads, or a place on the way there,"
"""The ``{folder}`` of :data:`OTHERS_WRITE` for a file or a folder that a link leads to.

The place is not named: a link may lead where the caller is not to know what there is."""


class Refused(guest.Refused, PermissionError):  # noqa: N818 - a kind of Refused
    """The daemon does not write a file or start a program there; ``str()`` says why.

    Where another user can write.  A refusal of a guest to the code
    that shows guests their refusals, and a file that cannot be written
    to the code that reports an ``OSError``: the owner is refused as a
    guest is.
    """


@singularity.takes_over("multiuser.project_files")
def others_write(path: str) -> bool:
    """Whether a user other than the caller can write *path*, its folder or a place on the way.

    Here nobody else can.

    Args:
        path: The file or folder the daemon is about to act on by itself.
    """
    return False


def others_write_by_link(path: str | os.PathLike[str]) -> bool:
    """Whether a symbolic link is on the way to *path* and :func:`others_write` holds of it.

    For a file of a place that is lent to nobody, the folder of the
    installed packages: only its user writes there, unless a link
    leads out of the place, so only a path with a link on its way is
    asked about.

    Args:
        path: The absolute path the daemon acts on by itself.
    """
    return os.path.realpath(path) != os.path.abspath(path) and others_write(os.fspath(path))
