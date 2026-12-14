# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The accounts of a connector: their names, their folders and their vault services.

Every connector can hold several accounts.  The account the calling code
works on is the binding of
:func:`kiss.agents.sorcar.channel_workspace.current_workspace` (the
``workspace`` option of a run, the ``--workspace`` flag of a channel CLI,
the account the status probe looks at); the two things every connector
keeps its sign-in in, its config file
(:class:`~kiss.agents.third_party_agents._channel_agent_utils.ChannelConfig`)
and its vault entry
(:mod:`kiss.agents.third_party_agents.muse_auth.client`), ask this module
where that account's are:

- The account ``default`` is where a connector's files and vault entry
  have always been: ``<KISS home>/third_party_agents/<connector>/`` and
  the vault service ``<root>`` (``telegram``).
- The account ``work`` has the folder
  ``<KISS home>/third_party_agents/<connector>/accounts/work/`` and the
  vault service ``<root>-work`` (``telegram-work``).  No root contains
  ``-`` and no account name does, so the accounts in the vault are read
  back from the service names (:func:`named`), and an account's service
  is never another connector's, a scratch enrollment's
  (``telegram-pending-<16 hex>``) or a Slack workspace's
  (``slack-<slug>-<hash>``).

An account name is checked where a path or a service is built from it
(:func:`checked`), so no name leaves the connector's folder.  Every path
of an account's file or folder is built here (:func:`path`), and for an
account other than ``default`` no step of it is a link, nor is a file
that is kept beside one of them, such as its lock file
(:func:`not_a_link`, :func:`open_beside`): what is read, written or
deleted under an account's name is in that account's folder and nowhere
else.  The account
``default`` keeps the files it always had, links the user made there
included.  Inside a guest context the connector's folder is in the
guest's store.
"""

from __future__ import annotations

import errno
import os
import re
from pathlib import Path
from typing import BinaryIO

from kiss.agents.sorcar.channel_workspace import current_workspace

DEFAULT = "default"
"""The account every connector has: its files and vault entry are the connector's own."""

_ACCOUNT_RE = re.compile(r"[a-z0-9][a-z0-9_]{0,31}")


def checked(account: str) -> str:
    """Return *account* when it is an account name.

    Args:
        account: The name to check.

    Returns:
        *account* unchanged.

    Raises:
        ValueError: When it is not 1 to 32 lowercase letters, digits and
            ``_`` starting with a letter or a digit; the text is for the user.
    """
    if not _ACCOUNT_RE.fullmatch(account):
        raise ValueError(
            f'{account!r} is not an account name: use lowercase letters, digits and "_", '
            "at most 32 characters"
        )
    return account


def path(channel_dir: Path, *parts: str) -> Path:
    """Return the path of a file or folder of the bound account of a connector.

    Args:
        channel_dir: The connector's folder, the default account's.
        *parts: The names from the account's folder down to the file
            (``"webhook", "config.json"``); none for the folder itself,
            and ``""`` adds no step.

    Returns:
        ``channel_dir / <parts>`` for the account ``default``, else
        ``channel_dir / "accounts" / <account> / <parts>``.

    Raises:
        ValueError: When the bound account is no account name, or a
            step from the connector's folder to the path (``accounts``,
            the account's folder, a folder in it, the file itself) is a
            link: what is read, written or deleted there would be
            another account's or another place's.  The text is for the user.
    """
    account = current_workspace()
    if account == DEFAULT:
        return channel_dir.joinpath(*parts)
    relative = Path("accounts", checked(account), *parts)
    link = _link(channel_dir, relative)
    if link is not None:
        raise _refusal(account, link)
    return channel_dir / relative


def _refusal(account: str, link: Path) -> ValueError:
    """Return the refusal of a path of *account* on which *link* is a link (a text for the user)."""
    return ValueError(f"the account {account!r} cannot be used: {link} is a link")


def not_a_link(beside: Path) -> Path:
    """Return *beside*, a file kept next to a file of the bound account, when it is no link.

    For a file whose name is made from the name of an account's file
    (:func:`path`), in the same folder: the lock file of a config or of
    a gateway's state.  The steps down to that folder are checked with
    the account's file; this checks the one step that is left.

    Args:
        beside: The path of the file.

    Returns:
        *beside* unchanged.

    Raises:
        ValueError: When the bound account is not ``default`` and
            *beside* is a link: what is opened there would be in
            another place.  The text is for the user.
    """
    account = current_workspace()
    if account != DEFAULT and beside.is_symlink():
        raise _refusal(account, beside)
    return beside


def open_beside(beside: Path) -> BinaryIO:
    """Open a file kept next to a file of the bound account, making it and its folder when missing.

    The lock file of a config or of a gateway's state is opened here,
    to be locked: nothing is read from it or written to it.

    Args:
        beside: The path of the file (:func:`not_a_link`).

    Returns:
        The open file.

    Raises:
        ValueError: When the bound account is not ``default`` and
            *beside* is a link, also one that is put there after the
            look at it: where the system can refuse to follow a link
            (``O_NOFOLLOW``), the file is opened that way.
    """
    account = current_workspace()
    not_a_link(beside)
    beside.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
    if account != DEFAULT:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(beside, flags, 0o666)
    except OSError as error:
        if account == DEFAULT or error.errno != errno.ELOOP:
            raise
        raise _refusal(account, beside) from None
    return os.fdopen(descriptor, "a+b")


def _link(channel_dir: Path, relative: Path) -> Path | None:
    """Return the first step from *channel_dir* along *relative* that is a link, if one is."""
    step, own = channel_dir, channel_dir.resolve()
    for part in relative.parts:
        step, own = step / part, own / part
        if step.resolve() != own:
            return step
    return None


def service(root: str, account: str = "") -> str:
    """Return the vault service of an account of the connector whose service is *root*.

    Args:
        root: The connector's vault service (``"telegram"``).  A name
            that contains ``-`` is an account's, a scratch enrollment's
            or a Slack workspace's already and is returned as it is, so
            mapping a name twice changes nothing.
        account: The account; ``""`` is the bound one.

    Returns:
        *root* for the account ``default``, else ``<root>-<account>``.

    Raises:
        ValueError: When the account is no account name.
    """
    account = account or current_workspace()
    if account == DEFAULT or "-" in root:
        return root
    return f"{root}-{checked(account)}"


def named(channel_dir: Path, root: str) -> list[str]:
    """Return the accounts other than ``default`` a connector has a folder or a vault entry for.

    Args:
        channel_dir: The connector's folder.
        root: The connector's vault service; ``""`` for a connector
            that keeps nothing in the vault.

    Returns:
        The account names, sorted.  An account listed here may be signed
        out: the caller checks each one.  An account whose folder is a
        link is not listed: :func:`path` refuses it.
    """
    # Imported here: the vault client maps every service through this module.
    from kiss.agents.third_party_agents.muse_auth.client import enrolled_services

    names = {path.name for path in (channel_dir / "accounts").glob("*/")}
    if root:
        prefix = f"{root}-"
        names.update(
            entry.removeprefix(prefix) for entry in enrolled_services() if entry.startswith(prefix)
        )
    return sorted(
        name
        for name in names - {DEFAULT}
        if _ACCOUNT_RE.fullmatch(name) and _link(channel_dir, Path("accounts", name)) is None
    )
