# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The owner of this machine, as the released code names who uses it.

A machine has one **owner**: the account it is signed in to the tunnel
server with (:func:`owner`).  A daemon of one user serves the owner and
nobody else: whoever the local connection or the remote password admits
is the owner, and a command that another daemon stamps with a different
address is refused (:data:`OWNER_ONLY`).

Where several users work on one machine, the owner lets other people
sign in, and who they are is kept by the private module
``multiuser.users`` (:mod:`kiss.core.singularity`); where it is
installed it answers :func:`machine_users`.  What is defined here is
what both kinds of daemon share: the texts, the one spelling of an
e-mail address, and who the owner is.
"""

from __future__ import annotations

import re
from pathlib import Path

from kiss.agents.sorcar.sea_settings import file_stamp
from kiss.core import singularity, user_config
from kiss.core.config import machine_path
from kiss.server import relay_key, tunnel_backends

MAX_ALLOWED_USERS = 100
"""How many users a machine has at most besides its owner."""

OWNER_ONLY = "Only the owner of this machine can change this."
"""The ``error`` text a user who is not the owner gets for an owner-only command."""

ONE_USER = "Only the owner signs in to this machine."
"""Why a daemon of one user lets nobody else in (an enrolment that names other users)."""

NOBODY = "<nobody>"
"""Names the owner of a machine that is signed in nowhere, where an empty text says something
else: an event that is meant for one user names that user (``connUser``), and an empty name
there means that it is meant for whoever holds the connection.  No account has this name:
it is neither an address nor a name that the tunnel server grants."""

_EMAIL = re.compile(r"[^@\s]+@[^@\s.]+(?:\.[^@\s.]+)+")
"""A well-formed address: something, ``@``, and a dotted host name; no white space."""

_EMAIL_MAX_CHARS = 254

_WHITE_SPACE = (
    "\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
"""The white space of Unicode (its ``White_Space`` property), which :func:`folded` removes."""


def folded(address: str) -> str:
    """Return *address* as addresses are compared: no white space around it, in lower case.

    The tunnel server tells a machine which account signs in, and is
    told whom the machine lets in: the two have to spell every address
    alike, so this is the spelling of the tunnel server.  White space
    is what Unicode calls so (:data:`_WHITE_SPACE`; ``str.strip``
    removes four control characters besides).  Lower case is, of each
    character, the one lower-case character that Unicode lists for it
    alone, whatever stands around it.  ``str.lower`` differs for two:
    it writes a capital I with a dot (U+0130) as an ``i`` and a
    combining dot, and a capital sigma that ends a word as a final
    sigma.  A spelling that this returns is left as it is by
    ``str.lower``, with which an address is lower-cased elsewhere.
    """
    return "".join(
        "i" if char == "\u0130" else char.lower() for char in address.strip(_WHITE_SPACE)
    )


def normalized_email(value: object) -> str:
    """Return *value* in the one spelling e-mail addresses are compared in.

    Args:
        value: Anything a client or a file may hold where an address belongs.

    Returns:
        The address lower-cased and without surrounding white space
        (:func:`folded`); empty when *value* is not a well-formed address.
    """
    email = folded(value) if isinstance(value, str) else ""
    return email if len(email) <= _EMAIL_MAX_CHARS and _EMAIL.fullmatch(email) else ""


def owner() -> str:
    """Return the owner of this machine; empty while nobody is signed in.

    The account the machine is signed in to the tunnel server with
    (:func:`tunnel_backends.account <kiss.server.tunnel_backends.account>`),
    lower-cased (:func:`folded`).  Reads the settings and the saved login.
    """
    return folded(tunnel_backends.account())


def settings_stamp() -> tuple[object, object, object]:
    """Return the revision of the files that name the owner of this machine.

    ``config.json``, the saved login of the tunnel server and that
    server's pinned key, on whose word the login is believed
    (:func:`file_stamp <kiss.agents.sorcar.sea_settings.file_stamp>` of
    each): another value once one of them was written, by this daemon
    or by anything else.  Costs three ``stat``.
    """
    return (
        file_stamp(user_config.CONFIG_PATH),
        file_stamp(tunnel_backends.saved_login_path()),
        file_stamp(relay_key.pins_path()),
    )


_owners: dict[Path, tuple[object, str]] = {}
"""By machine home: the :func:`settings_stamp` the owner was last read at, and that owner."""


def owner_now() -> str:
    """Return :func:`owner` as of now, for the cost of three ``stat``.

    The owner is read again only when a file that names it changed
    (:func:`settings_stamp`): what a daemon asks for every frame it is
    sent.  May be called from any thread.
    """
    home = machine_path()
    stamp = settings_stamp()
    seen = _owners.get(home)
    if seen is None or seen[0] != stamp:
        seen = _owners[home] = (stamp, owner())
    return seen[1]


@singularity.takes_over("multiuser.users")
def machine_users() -> list[str]:
    """Return the users of this machine: its owner, alone; nobody while nobody is signed in.

    What the machine sends to a machine it adds, for that machine to let
    them sign in (:func:`kiss.agents.sorcar.machines.add_and_introduce`).
    """
    own = owner()
    return [own] if own else []


@singularity.takes_over("multiuser.users")
def machine_user_providers() -> dict[str, str]:
    """Return who vouches for each user of :func:`machine_users`: the owner's provider, alone.

    A user is an account, an address and the provider that vouches for
    it (``google``, ``okta``): the machine sends this with its users to
    a machine it adds, which lets that account sign in and no other
    provider's that carries the address.  Empty while nobody is signed in.
    """
    own, provider = owner(), tunnel_backends.account_provider()
    return {own: provider} if own and provider else {}
