# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The files a daemon keeps for a guest, as the released code names them.

Where several users work on one machine, each person the owner lets
sign in (a guest) has a KISS home of their own, their store, and what
runs for a guest runs in that guest's context
(:mod:`kiss.core.user_context`).  All of it is the private module
``multiuser.user_store`` (:mod:`kiss.core.singularity`): where it is
installed it answers the calls of :func:`context`.  An installation
without it has one user, the owner, whose KISS home is the machine's:
nobody has a store there, and the function refuses.  A store is held
open for a task by the daemon that serves several users alone
(``TaskRunner._sender_context``).
"""

from __future__ import annotations

from kiss.core import guest, singularity
from kiss.core.user_context import UserContext

NO_STORES = "This machine keeps no files for anybody but its owner."
"""Why a daemon of one user has no context and no store for another user."""


@singularity.takes_over("multiuser.user_store")
def context(user: str) -> UserContext:
    """Return the guest context of *user* on this machine.

    Args:
        user: The guest's e-mail address.

    Raises:
        kiss.core.guest.Refused: Always here: this machine has no guests.
    """
    raise guest.Refused(NO_STORES)
