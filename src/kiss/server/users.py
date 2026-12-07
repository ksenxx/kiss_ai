# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The users of this machine: who may sign in, their sessions and who is here.

A machine has one **owner**: the account it is signed in to the tunnel
server with (:func:`owner`).  The owner lets other people in by listing
their e-mail addresses, the ``allowed_users`` of ``config.json``
(:func:`allowed_users`).  An allowed user signs in with a Google or Okta
account on the page a visitor gets (:mod:`kiss.server.visitor_login`); once
the tunnel server confirms the address, the daemon hands that browser a
**session token** (:meth:`Users.issue_token`), which the page then sends
exactly as it would send the remote password: in its ``auth`` frame and in
every later frame.  The owner keeps getting the remote password.

A token is 32 random bytes.  Only its SHA-384 is kept, with its user, in
``$KISS_HOME/users.json`` (mode 0600), so a restart of the daemon signs
nobody out and the file gets nobody in.  A session started while tokens
were kept under their SHA-256 stays good, and is kept under the SHA-384
from the next time its token is presented (:meth:`Users.session_digest`).
A token works only while its user
is on ``allowed_users`` (:meth:`Users.session_user`): a connection admitted
with it is shut out as soon as the user is taken off, as one with a wrong
password is.  The transport also refuses every token while remote access is
off (no remote password is set).  Changing the remote password ends no
token session.

A **guest** is an allowed user who is not the owner.  What a guest made on
this machine stays theirs when the owner takes them off the list, so the
daemon remembers who was ever allowed (:meth:`Users.guests_ever`):
``users.json`` holds the allowed users as the daemon last read them and
everybody taken off since, whichever way they were taken off (a command of
the owner, ``config.json`` edited by hand, even while no daemon ran).

The **roster** (:meth:`Users.roster`) is the owner, when there is one, and
every allowed user, whether they signed in yet or not: a user the owner
adds is on it at once, and a user taken off ``allowed_users`` leaves it.
A user is **online** while a page of theirs is connected
(:meth:`Users.opened`).

A daemon has one :class:`Users`, the only writer of ``users.json``.  Every
method of it may be called from any thread.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.sea_settings import file_stamp
from kiss.core import pqc, user_config
from kiss.core.config import machine_home
from kiss.core.user_config import _read_stored_config, save_config
from kiss.core.utils import atomic_write_text
from kiss.server import relay_key, tunnel_backends

logger = logging.getLogger(__name__)

MAX_ALLOWED_USERS = 100
"""How many addresses ``allowed_users`` holds at most."""

MAX_SESSIONS = 20
"""How many session tokens one user holds at most: a further sign-in ends the oldest."""

OWNER_ONLY = "Only the owner of this machine can change this."
"""The ``error`` text a user who is not the owner gets for an owner-only command."""

NOT_ALLOWED = "That account is not allowed to sign in to this machine."
"""The ``error`` of a sign-in whose account is neither the owner nor an allowed user."""

NO_OWNER = (
    "Sign in to the KISS tunnel server in Settings first: it confirms who signs in to this machine."
)
"""The ``error`` of an ``addAllowedUser`` while nobody is signed in to the tunnel server."""

OWNER_SETTINGS = frozenset({
    "remote_password", "allowed_users", "tunnel_provider", "tunnel_token", "tunnel_url",
    "kiss_relay_url", "kiss_relay_name", "kiss_relay_mode", "kiss_relay_login_provider",
})
"""The keys of ``config.json`` that only the owner may change.

Who gets in (the remote password, the allowed users) and how the machine
is reached (the tunneling mode and what its tunnels are set up with): a
``saveConfig`` that carries one is the owner's to send, like the commands
that set them.
"""

_EMAIL = re.compile(r"[^@\s]+@[^@\s.]+(?:\.[^@\s.]+)+")
"""A well-formed address: something, ``@``, and a dotted host name; no white space."""

_EMAIL_MAX_CHARS = 254


def normalized_email(value: object) -> str:
    """Return *value* in the one spelling e-mail addresses are compared in.

    Args:
        value: Anything a client or a file may hold where an address belongs.

    Returns:
        The address lower-cased and without surrounding white space; empty
        when *value* is not a well-formed address.
    """
    email = value.strip().lower() if isinstance(value, str) else ""
    return email if len(email) <= _EMAIL_MAX_CHARS and _EMAIL.fullmatch(email) else ""


def _addresses(values: list[Any]) -> list[str]:
    """Return the well-formed addresses of *values*, normalized, each once, in their order."""
    return list(dict.fromkeys(filter(None, map(normalized_email, values))))


def owner() -> str:
    """Return the owner of this machine; empty while nobody is signed in.

    The account the machine is signed in to the tunnel server with
    (:func:`tunnel_backends.account <kiss.server.tunnel_backends.account>`),
    lower-cased.  Reads the settings and the saved login.
    """
    return tunnel_backends.account().strip().lower()


def allowed_users() -> list[str]:
    """Return the addresses the owner lets sign in: ``allowed_users`` of ``config.json``.

    Each lower-cased and listed once, in the stored order; an entry that is
    not a well-formed address is left out.
    """
    return listed_users() or []


def listed_users() -> list[str] | None:
    """Return :func:`allowed_users` when ``config.json`` tells who they are; ``None`` when not.

    A file that is missing, cannot be read (cut short by a slip of the
    hand, say) or holds no setting lets nobody in, and says nothing about
    who was let in before.  Any other file names the allowed users:
    nobody, when ``allowed_users`` is not a list in it.
    """
    stored = _read_stored_config(Path(user_config.CONFIG_PATH))
    if not stored:
        return None
    listed = stored.get("allowed_users")
    return _addresses(listed if isinstance(listed, list) else [])


def checked_allowed_users(emails: object) -> list[str]:
    """Return *emails* as the list ``allowed_users`` is to hold.

    Args:
        emails: What a ``setAllowedUsers`` command carries.

    Returns:
        The addresses lower-cased, each once, in their order; blank entries
        are left out.

    Raises:
        ValueError: *emails* is not a list, one of its entries is neither
            blank nor a well-formed address, or it names more than
            :data:`MAX_ALLOWED_USERS` users.  Its text is for the user.
    """
    if not isinstance(emails, list):
        raise ValueError("The allowed users must be a list of e-mail addresses.")
    named = [entry for entry in emails if not (isinstance(entry, str) and not entry.strip())]
    for entry in named:
        if not normalized_email(entry):
            shown = entry if isinstance(entry, str) else json.dumps(entry, default=str)
            raise ValueError(f"Not an e-mail address: {shown[:_EMAIL_MAX_CHARS]}")
    allowed = _addresses(named)
    if len(allowed) > MAX_ALLOWED_USERS:
        raise ValueError(f"At most {MAX_ALLOWED_USERS} users can be allowed.")
    return allowed


def sign_in_providers() -> list[str]:
    """Return the providers a visitor may sign in with, the owner's first.

    None while nobody is signed in to the tunnel server, which confirms
    every sign-in.  Only the owner's while no other user is allowed: the
    owner is then the one account that gets in.  Every provider of
    :data:`tunnel_backends.LOGIN_PROVIDERS
    <kiss.server.tunnel_backends.LOGIN_PROVIDERS>` otherwise.
    Reads the settings and the saved login.
    """
    own = tunnel_backends.account_provider()
    if not own:
        return []
    if not allowed_users():
        return [own]
    return [own, *(name for name in tunnel_backends.LOGIN_PROVIDERS if name != own)]


def token_digest(token: str) -> str:
    """Return the SHA-384 of the session token *token*, the only form a token is kept in.

    A lone surrogate, which a JSON frame may carry where a token belongs, is
    hashed like any other character.
    """
    return pqc.digest(token.encode("utf-8", "surrogatepass"))


def _sha256_token_digest(token: str) -> str:
    """Return the SHA-256 of *token*, the form tokens were kept in before SHA-384.

    Only looked up, to find a session of that time
    (:meth:`Users.session_digest`); nothing is stored under it any more.
    """
    return hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()


def _users_path() -> Path:
    """Return where the sessions and the roster are kept: ``$KISS_HOME/users.json``."""
    return machine_home() / "users.json"


def _stored_addresses(listed: object) -> frozenset[str]:
    """Return the well-formed addresses of *listed*, a list ``users.json`` holds, normalized."""
    return frozenset(_addresses(listed)) if isinstance(listed, list) else frozenset()


def _stored_users() -> tuple[dict[str, int], dict[str, str], frozenset[str], frozenset[str]]:
    """Return what ``users.json`` holds.

    The file is ``{"lastLogin": {user: unix seconds}, "sessions": {SHA-384
    of a token: user}, "allowedUsers": [user], "formerUsers": [user]}``,
    the oldest session first.  A session started before SHA-384 is still
    under the SHA-256 of its token.  ``allowedUsers`` is the allowed users
    as the daemon last read them from the settings and ``formerUsers``
    everybody taken off them since.  A missing or damaged file holds
    nothing, and a damaged entry is left out: the next write replaces the
    file.

    Returns:
        The last sign-in of each user, the user of each session by its
        token's digest, the allowed users as last read, and the former
        users.
    """
    try:
        stored = json.loads(_users_path().read_text("utf-8"))
    except (OSError, ValueError):
        stored = None
    fields = stored if isinstance(stored, dict) else {}
    last_login, sessions = fields.get("lastLogin"), fields.get("sessions")
    return (
        {user: at for user, at in last_login.items() if user and type(at) is int}
        if isinstance(last_login, dict) else {},
        {digest: user for digest, user in sessions.items() if user and isinstance(user, str)}
        if isinstance(sessions, dict) else {},
        _stored_addresses(fields.get("allowedUsers")),
        _stored_addresses(fields.get("formerUsers")),
    )


class Users:
    """Who may sign in to this machine, their session tokens and their open pages."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # What users.json holds, read at first use: the last sign-in of
        # each user, and the user of each session by its token's digest.
        self._last_login: dict[str, int] = {}
        self._sessions: dict[str, str] = {}
        # Also of users.json: the allowed users as the settings last told
        # them, and everybody taken off them since (see _note_listed).
        self._listed: frozenset[str] = frozenset()
        self._former: frozenset[str] = frozenset()
        self._loaded = False
        # The owner and the allowed users (None: the settings do not
        # tell, see listed_users) with the revisions of the three files
        # they were read from, replaced in one assignment (as
        # RemoteAccessServer._remote_password_cache).
        self._settings: tuple[object, str, frozenset[str] | None] = (None, "", None)
        # Held while this daemon changes the allowed users, so that an
        # address is added (add_allowed) to the list as it is then.
        self._allowed_lock = threading.RLock()
        # Connection id of every open page -> the digest of the session
        # token that admitted it ("" for a connection of the owner).
        self._pages: dict[str, str] = {}

    def settings_stamp(self) -> tuple[object, object, object]:
        """Return the revision of the files that name the owner and the allowed users.

        ``config.json``, the saved login of the tunnel server and that
        server's pinned key, on whose word the login is believed
        (:func:`file_stamp` of each): another value once one of them was
        written, by this daemon or by anything else.  Costs three ``stat``.
        """
        return (
            file_stamp(Path(user_config.CONFIG_PATH)),
            file_stamp(tunnel_backends.saved_login_path()),
            file_stamp(relay_key.pins_path()),
        )

    def _owner_and_listed(self) -> tuple[str, frozenset[str] | None]:
        """Return the owner and the listed users as of now, for the cost of three ``stat``.

        Both are read again only when ``config.json``, the saved login of
        the tunnel server or its pinned key changed
        (:meth:`settings_stamp`).  Who is taken off the allowed users is
        noted then (:meth:`_note_listed`), before anybody is told the new
        list.
        """
        stamp = self.settings_stamp()
        settings = self._settings
        if settings[0] != stamp:
            listed = listed_users()
            settings = (stamp, owner(), None if listed is None else frozenset(listed))
            if settings[2] is not None:
                self._note_listed(settings[2])
            self._settings = settings
        return settings[1], settings[2]

    def _note_listed(self, listed: frozenset[str]) -> None:
        """Remember that the settings name *listed* as the allowed users.

        Whoever was listed at the last reading and is not any more becomes
        a former user, and stays one.  The sessions of everybody who is
        not listed end, as :meth:`set_allowed` ends them: a user who is
        listed again signs in anew.  The last reading is kept in
        ``users.json``, so a user taken off while no daemon ran is noticed
        by the next one.  No user ever leaves the two sets together and no
        session comes back, so two threads that read the settings at once
        may note them in either order.  Must not be called with the lock
        held.
        """
        with self._lock:
            self._load()
            former = self._former | (self._listed - listed)
            sessions = {digest: user for digest, user in self._sessions.items() if user in listed}
            if (listed, former, sessions) != (self._listed, self._former, self._sessions):
                self._listed, self._former, self._sessions = listed, former, sessions
                self._save()

    def _owner_and_allowed(self) -> tuple[str, frozenset[str]]:
        """Return the owner and the allowed users as of now (:meth:`_owner_and_listed`)."""
        own, listed = self._owner_and_listed()
        return own, listed or frozenset()

    def owner(self) -> str:
        """Return the owner of this machine (:func:`owner`); empty while nobody is signed in."""
        return self._owner_and_allowed()[0]

    def allowed(self) -> list[str]:
        """Return the addresses the owner lets sign in (:func:`allowed_users`), sorted."""
        return sorted(self._owner_and_allowed()[1])

    def listed(self) -> frozenset[str] | None:
        """Return the allowed users when the settings tell who they are (:func:`listed_users`).

        Returns:
            The addresses, be it none; ``None`` while ``config.json`` is
            missing or cannot be read: nobody is allowed then, and nobody
            was taken off.
        """
        return self._owner_and_listed()[1]

    def _load(self) -> None:
        """Read ``users.json`` at the first call.  The caller holds the lock."""
        if not self._loaded:
            self._last_login, self._sessions, self._listed, self._former = _stored_users()
            self._loaded = True

    def _save(self) -> None:
        """Write ``users.json`` (mode 0600, atomically).  The caller holds the lock.

        A file that cannot be written costs the sessions their survival of
        a restart, nothing else: they stay good in this process.
        """
        content = {
            "lastLogin": self._last_login,
            "sessions": self._sessions,
            "allowedUsers": sorted(self._listed),
            "formerUsers": sorted(self._former),
        }
        try:
            atomic_write_text(_users_path(), json.dumps(content, indent=2), mode=0o600)
        except OSError as exc:
            logger.warning("Could not save the user sessions: %s", exc)

    def record_sign_in(self, user: str) -> None:
        """Record that *user*, the owner, signed in now.

        Args:
            user: The owner's address as the tunnel server confirmed it.
        """
        with self._lock:
            self._load()
            self._last_login[user] = int(time.time())
            self._save()

    def issue_token(self, user: str) -> str:
        """Start a session of the allowed user *user*, who signed in now.

        The roster tells this sign-in as the user's last.  A user who
        holds :data:`MAX_SESSIONS` tokens loses the oldest.

        Args:
            user: The address the tunnel server confirmed, lower-cased.

        Returns:
            The session token, which this is the only chance to read (its
            SHA-384 is what is kept); empty when *user* is not an allowed
            user.
        """
        if user not in self._owner_and_allowed()[1]:
            return ""
        token = pqc.new_token()
        with self._lock:
            self._load()
            self._last_login[user] = int(time.time())
            self._sessions[token_digest(token)] = user
            held = [digest for digest, holder in self._sessions.items() if holder == user]
            for digest in held[:-MAX_SESSIONS]:
                del self._sessions[digest]
            self._save()
        return token

    def session_digest(self, token: str) -> str:
        """Return the digest of the session that *token* opens for a client.

        The one look-up that is given the token itself, so the one that
        finds a session started before SHA-384, which is kept under the
        SHA-256 of its token: that session is kept under the SHA-384 from
        this call on, in its place among the sessions.

        Args:
            token: What a client presented as its session token.

        Returns:
            The :func:`token_digest` of *token*, which names its session in
            every other method; empty when no session has that token or
            its user is no longer an allowed user.
        """
        digest = token_digest(token)
        with self._lock:
            self._load()
            if digest not in self._sessions:
                sha256 = _sha256_token_digest(token)
                if sha256 in self._sessions:
                    self._sessions = {
                        digest if kept == sha256 else kept: user
                        for kept, user in self._sessions.items()
                    }
                    self._save()
        return digest if self.session_user(digest) else ""

    def session_user(self, digest: str) -> str:
        """Return the user of the session whose token hashes to *digest*.

        Args:
            digest: The :func:`token_digest` of what a client presented.

        Returns:
            The user's address; empty when no session has that token or
            its user is no longer an allowed user.
        """
        with self._lock:
            self._load()
            user = self._sessions.get(digest, "")
        return user if user in self._owner_and_allowed()[1] else ""

    def set_allowed(self, emails: list[str]) -> None:
        """Make *emails* the allowed users and end the sessions of everybody else.

        A user no longer listed loses their tokens, leaves the roster and
        is a former user from here on (:meth:`guests_ever`).

        Args:
            emails: The addresses, as :func:`checked_allowed_users` returns them.

        Raises:
            TimeoutError: ``config.json`` was locked for too long; nothing changed.
            OSError: ``config.json`` could not be read or written; nothing changed.
        """
        with self._allowed_lock:
            save_config({"allowed_users": emails})
        # Reads the list just saved, which notes who is no longer on it.
        keep = {*emails, self.owner()}
        with self._lock:
            self._load()
            self._last_login = {
                user: at for user, at in self._last_login.items() if user in keep
            }
            self._sessions = {
                digest: user for digest, user in self._sessions.items() if user in emails
            }
            self._save()

    def add_allowed(self, email: object) -> None:
        """Let the person with the address *email* sign in, besides the users allowed so far.

        Nobody's session ends.  An address that is allowed already
        changes nothing.

        Args:
            email: What an ``addAllowedUser`` command carries.

        Raises:
            ValueError: *email* is not a well-formed address, or
                :data:`MAX_ALLOWED_USERS` users are allowed already.  Its
                text is for the user.
            TimeoutError: ``config.json`` was locked for too long; nothing changed.
            OSError: ``config.json`` could not be read or written; nothing changed.
        """
        added = checked_allowed_users([email])
        if not added:
            raise ValueError("Enter an e-mail address.")
        with self._allowed_lock:
            listed = allowed_users()
            if added[0] not in listed:
                self.set_allowed(checked_allowed_users([*listed, *added]))

    def user_of(self, digest: str) -> str:
        """Return the user of a connection admitted with the token hashing to *digest*.

        Args:
            digest: The digest of the session token that admitted the
                connection; empty for one admitted any other way.

        Returns:
            The token's user (empty once that session ended); the owner for
            an empty *digest*.
        """
        return self.session_user(digest) if digest else self.owner()

    def opened(self, conn_id: str, digest: str) -> None:
        """Record that a page connected: its user is online while it stays.

        Args:
            conn_id: The connection's id.
            digest: The digest of the session token that admitted it; empty
                for a connection of the owner.
        """
        with self._lock:
            self._pages[conn_id] = digest

    def closed(self, conn_id: str) -> None:
        """Record that the page connected as *conn_id* is gone (a no-op for any other id)."""
        with self._lock:
            self._pages.pop(conn_id, None)

    def pages(self) -> dict[str, str]:
        """Return the open pages: for each connection id the digest it was opened with.

        Returns:
            A copy, oldest connection first; the digest is empty for a
            connection of the owner (see :meth:`opened`).
        """
        with self._lock:
            return dict(self._pages)

    def _pages_by_user(self) -> dict[str, list[str]]:
        """Return the connection ids of the open pages of each user who has one."""
        by_user: dict[str, list[str]] = {}
        for conn_id, digest in self.pages().items():
            by_user.setdefault(self.user_of(digest), []).append(conn_id)
        return by_user

    def connections(self, user: str) -> list[str]:
        """Return the connection ids of the open pages of *user*.

        Args:
            user: An address of the roster.

        Returns:
            The ids, oldest connection first; none for an empty *user*.
        """
        return self._pages_by_user().get(user, []) if user else []

    def roster(self) -> list[dict[str, Any]]:
        """Return the users of this machine, as the ``users`` event lists them.

        Returns:
            ``{"email", "owner", "online", "lastLogin"}`` for the owner
            (when somebody is signed in to the tunnel server) and then,
            ordered by address, for every allowed user.  ``lastLogin`` is
            in unix seconds, 0 for a user who never signed in (the owner:
            from another browser); such a user is not online.
        """
        own, allowed = self._owner_and_allowed()
        online = self._pages_by_user()
        with self._lock:
            self._load()
            last_login = dict(self._last_login)
        names = [own] if own else []
        names += sorted(user for user in allowed if user != own)
        return [
            {
                "email": user,
                "owner": user == own,
                "online": user in online,
                "lastLogin": last_login.get(user, 0),
            }
            for user in names
        ]

    def in_roster(self, user: str) -> bool:
        """Whether *user* is the owner or an allowed user."""
        own, allowed = self._owner_and_allowed()
        return bool(user) and (user == own or user in allowed)

    def guests_ever(self) -> list[str]:
        """Return the guests of this machine, those taken off the allowed users included.

        The allowed users and everybody taken off them since the daemon
        keeps track (:meth:`_note_listed`): the people whose tasks, chats
        and projects are their own, not the owner's.  While ``config.json``
        cannot be read, the users it named last still count.

        Returns:
            The addresses, lower-cased and sorted, without the address the
            owner is signed in with now.
        """
        own, allowed = self._owner_and_allowed()
        with self._lock:
            self._load()
            guests = allowed | self._listed | self._former
        return sorted(guests - {own})
