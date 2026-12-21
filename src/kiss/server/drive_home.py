# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The Drive home of a user, as the released code names it.

Where several users work on one machine, each has a home folder in the
Drive of KISS Office that is theirs alone, and the user's default work
folder on the machine is kept alike with it.  What does that is the
private module ``multiuser.drive_home`` (:mod:`kiss.core.singularity`):
where it is installed it answers the calls of the functions below.  An
installation without it has no Drive home: nothing is mirrored, and a
daemon works in the folder it always did.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

from kiss.core import singularity

TASK_WAIT_SECONDS = 5.0
"""How long the start of a task waits for the Drive home to be brought in line, at most."""


@singularity.takes_over("multiuser.drive_home")
def sync(folder: str = "", wait: float = 0.0) -> None:
    """Ask for the Drive home of whoever the calling code runs for to be brought in line.

    Here there is none, and nothing is done.

    Args:
        folder: When given, a file or folder that was changed: only a
            change in the folder that is mirrored asks for anything.
        wait: How many seconds to wait for it to be done, at most.
    """


@singularity.takes_over("multiuser.drive_home")
def default_work_dir(chosen: str, explicit: str | None) -> str:
    """Return the work folder of a daemon that starts.

    Here it is *chosen*, as :func:`kiss.core.user_config.startup_work_dir`
    decided it.  Where users have a Drive home, the owner's is the
    answer when no folder was chosen.

    Args:
        chosen: What ``startup_work_dir`` returned.
        explicit: The folder the daemon was started with, if any.
    """
    return chosen


@contextlib.contextmanager
def syncing(*changed: str) -> Iterator[None]:
    """Run the block, then ask for the Drive home to be brought in line (:func:`sync`).

    Args:
        *changed: The files and folders that the block may change; an
            empty one is passed over.
    """
    try:
        yield
    finally:
        for path in changed:
            if path:
                sync(path)
