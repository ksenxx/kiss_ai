# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Redaction of the key store's secrets in tool output.

A tool can print a credential of the key store of ``$KISS_HOME``
(:mod:`kiss.core.key_store`): a ``kiss-keys export``, an ``env`` or ``ps``
listing, a test failure that quotes it.
Tool output is stored in ``events.db`` and sent to the model's provider,
so before either happens every value of the store in it is replaced by the
name of its variable (``ANTHROPIC_API_KEY``): :func:`redact_secrets` for a
whole tool result, :class:`StreamRedactor` for the output shown while a
command runs.  What a variable is called does not decide whether its value
is a secret.  Only a value under 8 characters (:data:`_MIN_SECRET_CHARS`)
and the region (:data:`_NOT_SECRET`) are left alone.

The store is the caller's: the machine's for the owner, the guest's own
inside a guest context (:mod:`kiss.core.user_context`).  The output of a
guest's run is redacted of the machine's secrets as well: the daemon makes
the guest's model calls with the machine's keys where the guest has none.
The secrets kept outside a store (:func:`add_secrets`: the API keys of the
projects) are replaced in the output of every run, whoever they are of.

A value that stands whole is replaced whoever it is a secret of.  The end of
an output still arriving is held back while it may begin a secret
(:meth:`_Secrets.split`), and that for the caller's own secrets alone: those
of the caller's store and those added as the caller's.  Held back for a
secret of somebody else, the end would tell the caller that the secret
begins with it: a guest who prints a guess and sees whether it is shown at
once would learn the machine's key, or the key of another user's project, a
character at a time.  The price: a secret of somebody else that two pieces
of live output cut between them is shown as it arrives (the tool's result,
redacted whole, names its variable), and the start read of a longer text (a
line clipped to its budget) can end in the beginning of one.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Collection
from pathlib import Path

from kiss.core import key_store, user_context
from kiss.core.locked import locked_call
from kiss.core.user_config import _parse_env_assignment, api_keys_env_path

_NOT_SECRET = frozenset({"AWS_REGION"})
"""The one variable of the store whose value is left alone.

The store keeps the Bedrock region beside the Bedrock credentials
(:data:`~kiss.core.user_config.API_KEY_ENV_VARS`).  Its value, ``us-east-1``,
is a public word of source files, documentation and command output: shown as
``AWS_REGION`` there, a file would read differently from what it holds, and
an edit made from that reading would fail or write the name into the file.
"""

_MIN_SECRET_CHARS = 8
"""A shorter value is not replaced: ordinary output would hold it by chance."""


def _is_secret(name: str, value: str) -> bool:
    """Return whether *value*, the value of variable *name*, is replaced in tool output."""
    return len(value) >= _MIN_SECRET_CHARS and name not in _NOT_SECRET


class _Secrets:
    """The secrets of one reading of the key store, and those read from it earlier.

    Args:
        store_text: The text of the key store.
        earlier: The ``names`` of the reading before this one.  A value the
            store held then stays a secret: a command started before a key was
            rotated or removed still prints the old one.
        own: The values that are the caller's own secrets (``own`` below);
            ``None`` when all of them are.

    Attributes:
        names: The variable name that replaces each secret value.  A value two
            variables hold goes by the first name in sorted order, and a value
            the store no longer holds keeps the name it had.
        pattern: Matches a secret value, the longest first, so that a value
            which contains another is replaced whole.
        own: The values the end of an output is held back for (:meth:`split`):
            the caller's own secrets.  A secret of somebody else is replaced
            where it stands whole and nothing waits for it (see the module
            docstring).
        tail_chars: The characters a cut-off secret of ``own`` can end with:
            output that ends with any other character holds back nothing.
    """

    def __init__(
        self, store_text: str, earlier: dict[str, str], own: Collection[str] | None = None
    ) -> None:
        self.names: dict[str, str] = {}
        assignments = filter(None, map(_parse_env_assignment, store_text.splitlines()))
        for name, value in sorted(assignments):
            if _is_secret(name, value):
                self.names.setdefault(value, name)
        self.names = earlier | self.names
        values = sorted(self.names, key=len, reverse=True)
        self.pattern = re.compile("|".join(map(re.escape, values)))
        self.own: Collection[str] = self.names.keys() if own is None else own
        self.tail_chars = frozenset("".join(value[:-1] for value in self.own))

    def name(self, match: re.Match[str]) -> str:
        """Return the variable name that replaces the secret value *match* found."""
        return self.names[match.group()]

    def redact(self, text: str) -> str:
        """Return *text* with every secret value replaced by its variable's name."""
        return self.pattern.sub(self.name, text) if self.names else text

    def split(self, text: str) -> tuple[str, str]:
        """Return *text* redacted up to the end that may open a secret, and that end.

        *text* is the beginning of an output still arriving.  Its end may open a
        secret when it is a proper prefix of a secret value of ``own``, which the
        rest of the output can complete; it is returned as it is, to be split
        again with what arrives next.
        """
        if not self.names:
            return text, ""
        held = self._held_from(text, 0)
        shown = ""
        at = 0
        for match in self.pattern.finditer(text):
            if match.start() >= held:
                break
            if match.end() > held:
                # A whole secret ends past the held-back point: only what follows it may wait.
                held = self._held_from(text, match.end())
            shown += text[at : match.start()] + self.name(match)
            at = match.end()
        return shown + text[at:held], text[held:]

    def _held_from(self, text: str, start: int) -> int:
        """Return the first index from *start* on where the rest of *text* may open a secret.

        ``len(text)`` when no rest is a proper prefix of a secret value of ``own``.
        """
        held = len(text)
        if not text or text[-1] not in self.tail_chars:
            return held
        for value in self.own:
            at = text.find(value[0], max(start, len(text) - len(value) + 1), held)
            while at != -1 and not value.startswith(text[at:]):
                at = text.find(value[0], at + 1, held)
            if at != -1:
                held = at
        return held


_stores: dict[str, tuple[key_store.State | None, _Secrets]] = {}
"""What is known of each key store, by its path, and the state of its files that it was read from.

One entry per store (the machine's, each guest's): the runs of two users
that take turns do not make each other's store forget what it held.
"""
_NO_SECRETS = _Secrets("", {})
"""What is known of a store never read, and of a caller nothing was added as the own of."""
_outside_store = _Secrets("", {})
"""The secrets kept elsewhere than in a key store (:func:`add_secrets`), whoever they are of."""
_own_outside: dict[str, _Secrets] = {}
"""Those of :data:`_outside_store` added as a caller's own, by the path of that caller's store."""
_unions: dict[str, tuple[tuple[_Secrets, ...], _Secrets]] = {}
"""By the path of a caller's store: the sets the caller's secrets are made of, and those secrets."""
_reading = threading.RLock()
"""Held while a changed store is read and merged into :data:`_stores`.

Reentrant for ``locked_call``: tool results are redacted on the task thread,
where a Stop injection can land right after a plain ``with`` took the lock
(CPython 3.14 has a check point there) and leave it held for good, with every
later tool result of the daemon waiting on it.
"""


def _secrets() -> _Secrets:
    """Return the secrets to replace in the output of the caller's run.

    Those of the caller's key store (:func:`_store_secrets`), in a guest
    context those of the machine's store too, and those kept outside a
    store, whoever they are of.  The caller's own among them (``own``: what
    the end of a stream waits for) are those of the caller's store and those
    added as the caller's (:func:`add_secrets`).  They are one set, which is
    built again only when one of the sets it is made of has changed.
    """
    path = api_keys_env_path()
    own = machine = _store_secrets(path)
    if user_context.current() is not None:
        with user_context.use(None):
            machine = _store_secrets(api_keys_env_path())
    added = _own_outside.get(str(path), _NO_SECRETS)
    parts = (_outside_store, machine, own, added)
    made = _unions.get(str(path))
    # A set is never changed: one that holds other secrets is another object.
    if made is None or made[0] != parts:
        # A value that several sets hold goes by the name the caller gave it.
        names = parts[0].names | machine.names | added.names | own.names
        caller = _Secrets("", names, own.names.keys() | added.names.keys())
        made = _unions[str(path)] = (parts, caller)
    return made[1]


def _store_secrets(path: Path) -> _Secrets:
    """Return the secrets of the key store at *path*, read again only when a file has changed.

    *path* is the store's ``api_keys.env``; the sealed store is beside it
    (:mod:`kiss.core.key_store`).  A call reads the store's files, a few kilobytes,
    and opens nothing sealed.  The secrets are worked out again when a file holds
    other bytes than those they were last worked out from
    (:func:`kiss.core.key_store.state`), which is how a key saved while the daemon runs
    is known from the next tool call on.  The time, size and inode of a file do not
    tell that: after two saves of values as long as each other a file can have all
    three as before.

    What was read from the store stays known while the process lives: a key
    rotated or removed while a command runs is still replaced in what that
    command prints, and a store that goes missing or unreadable keeps the
    secrets last read from it.  A store at another path starts with none.
    Two tool calls that find the store changed read it one after the other,
    each on top of what the one before has published, so neither puts back
    an older reading.
    """
    found = key_store.state(path.parent)
    state, known = _stores.get(str(path), (None, _NO_SECRETS))
    if found == state:
        return known
    return locked_call(_reading, _read_changed_store, path, found)


def _read_changed_store(path: Path, found: key_store.State) -> _Secrets:
    """Return the secrets of the store at *path* in the state *found*, kept or worked out.

    Runs under :data:`_reading`.  *found* is what the store's files held when
    they were read, and the secrets are those of *found*
    (:func:`kiss.core.key_store.readable`), not of the files as a save has left
    them since: what is kept for a state is what that state held.  A part of the
    store that does not open (a sealed file this machine did not seal) makes it
    no store the daemon uses, but a shell or a command can show what the other
    parts hold all the same: their secrets are learnt, and nothing is kept for
    the state, so the next call tries again.
    """
    state, known = _stores.get(str(path), (None, _NO_SECRETS))
    if found == state:
        return known
    text, whole = key_store.readable(found)
    known = _Secrets(text, known.names)
    _stores[str(path)] = (found if whole else None, known)
    return known


def add_secrets(named: dict[str, str], own: bool = True) -> None:
    """Treat the values of *named* as secrets from now on, like those of the key store.

    For the credentials kept elsewhere than in ``api_keys.env``: the API
    keys of a project (``history.db``, table ``projects``), which a task
    can print with a query of that database or find in the environment
    of its commands.  As for the store, a value under 8 characters and
    the region are left alone, and a value stays a secret while the
    process lives.  They are replaced in the output of every run; the
    end of a stream waits for them only in the runs of the caller they
    are the own secrets of (see the module docstring).

    Args:
        named: Variable name to value.
        own: Whether they are secrets of whoever the calling code runs
            for (the guest of :func:`kiss.core.user_context.current`,
            else the owner of the machine): the keys of a project of
            theirs.  ``False`` for a secret of somebody else.
    """
    locked_call(_reading, _add_secrets_locked, named, str(api_keys_env_path()) if own else None)


def _add_secrets_locked(named: dict[str, str], store: str | None) -> None:
    """Add the secrets of *named* to those kept outside a store; runs under :data:`_reading`.

    Args:
        named: Variable name to value.
        store: The path of the store of the caller they are the own secrets
            of; ``None`` for secrets of somebody else.
    """
    global _outside_store
    secrets = {
        value: name
        for name, value in sorted(named.items(), reverse=True)
        if _is_secret(name, value)
    }
    _outside_store = _with(_outside_store, secrets)
    if store is not None:
        _own_outside[store] = _with(_own_outside.get(store, _NO_SECRETS), secrets)


def _with(known: _Secrets, secrets: dict[str, str]) -> _Secrets:
    """Return *known* and the *secrets* (value to name) it does not hold; *known* when none."""
    added = {value: name for value, name in secrets.items() if value not in known.names}
    return _Secrets("", known.names | added) if added else known


def redact_secrets(text: str) -> str:
    """Return *text* with every secret of the key store replaced by its variable's name.

    A secret is the value, of at least 8 characters, of any assignment of
    ``api_keys.env`` but that of the region (``AWS_REGION``), whatever the
    variable is called, including a value the store held earlier in the life
    of this process.  Called on every tool result before it is printed (the
    event ``events.db`` stores) or handed to the model.

    Args:
        text: The output of a tool.

    Returns:
        *text* itself when it holds no secret; otherwise *text* with
        ``ANTHROPIC_API_KEY`` where the value of that variable stood.
    """
    return _secrets().redact(text)


class StreamRedactor:
    """Shows the output of one command, redacted, while it arrives in pieces.

    Two pieces can cut a secret between them, so the end of what has arrived is
    held back while it may open a secret of the caller's own (it is a proper
    prefix of one), until the next piece or :meth:`flush`.  Nothing else waits,
    and what is shown adds up to :func:`redact_secrets` of the whole output,
    but for a secret of somebody else that two pieces cut between them, which
    is shown as it arrived (see the module docstring).  The store is consulted
    for every piece, so a key saved while the command runs is replaced in the
    output that follows, and one rotated out meanwhile stays replaced.

    Args:
        show: Receives the redacted output in pieces, none of them empty (the
            stream callback of the tool); ``None`` when nobody watches.
    """

    def __init__(self, show: Callable[[str], None] | None) -> None:
        self._show = show
        self._held = ""

    def feed(self, piece: str) -> None:
        """Show *piece*, redacted, except an end that may open a secret.

        Args:
            piece: The next piece of the command's output.
        """
        if self._show is None:
            return
        shown, self._held = _secrets().split(self._held + piece)
        if shown:
            self._show(shown)

    def flush(self) -> None:
        """Show the end still held back, redacted: the command has ended."""
        held, self._held = self._held, ""
        if held and self._show is not None:
            self._show(_secrets().redact(held))
