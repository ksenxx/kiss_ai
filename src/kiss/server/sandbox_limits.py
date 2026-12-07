# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The owner's notice of what the sandbox of the guests' programs cannot promise.

The programs of the people the owner lets sign in run in a sandbox.
While somebody else may sign in, the daemon sends every page of the
owner that connects (the ``ready`` handler's bootstrap events) the
sentences of :func:`kiss.core.sandbox.limits` for this machine and its
kernel: what the owner accepts by letting other people run programs on
it.  Nothing is kept when the notice is sent, so a page that leaves
before it shows the notice gets it at its next ``ready``.  The toast's
"Do not show this again" checkbox ends it: the ``dismissNotice`` command
keeps the digest of the sentences in ``$KISS_HOME/.sandbox-limits-dismissed``,
which silences them in every browser of this daemon and of the ones
started later.  Other sentences (another kernel, another version) are
told again.
"""

from __future__ import annotations

from typing import Any

from kiss.core import pqc, sandbox
from kiss.core.brand import PRODUCT_NAME
from kiss.core.config import machine_home

SANDBOX_LIMITS_DISMISSED = ".sandbox-limits-dismissed"
"""Basename, under ``$KISS_HOME``, of the digest of the sentences the owner dismissed."""

NOTICE_ID = "guest-sandbox-limits"
"""The notification id: one toast per page, replaced on reconnect."""


def _message() -> str:
    """Return the text of the notice: the limits of the sandbox on this machine."""
    return (
        "The programs of the people you let sign in to this machine run in a sandbox. "
        "On this machine:\n" + "\n".join(f"\u2022 {limit}" for limit in sandbox.limits())
    )


def sandbox_limits_notice() -> dict[str, Any] | None:
    """The sticky ``notification`` event of the sandbox's limits, else ``None``.

    ``None`` once the owner ticked "Do not show this again" for these
    sentences (see :func:`dismiss_sandbox_limits_notice`).
    """
    message = _message()
    dismissed = machine_home() / SANDBOX_LIMITS_DISMISSED
    if dismissed.is_file() and dismissed.read_bytes() == pqc.digest(message.encode()).encode():
        return None
    return {
        "type": "notification",
        "id": NOTICE_ID,
        "severity": "warning",
        "sticky": True,
        "title": f"{PRODUCT_NAME}: what the sandbox of your guests' programs cannot prevent",
        "message": message,
        "dontShowAgain": True,
    }


def dismiss_sandbox_limits_notice() -> None:
    """Record the "Do not show this again" choice: keep the digest of the sentences.

    Best-effort, like the tips opt-out: an unwritable ``$KISS_HOME``
    only means the notice shows again once the daemon is started anew.
    """
    try:
        (machine_home() / SANDBOX_LIMITS_DISMISSED).write_text(pqc.digest(_message().encode()))
    except OSError:
        pass
