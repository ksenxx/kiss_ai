# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Redaction of the key store's secrets in tool output.

A tool can print a credential of ``$KISS_HOME/api_keys.env``: a ``cat`` of
the store, an ``env`` or ``ps`` listing, a test failure that quotes it.
Tool output is stored in ``history.db`` and sent to the model's provider,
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
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from pathlib import Path

from kiss.core import user_context
from kiss.core.locked import locked_call
from kiss.core.user_config import _parse_env_assignment, _read_user_text, api_keys_env_path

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

    Attributes:
        names: The variable name that replaces each secret value.  A value two
            variables hold goes by the first name in sorted order, and a value
            the store no longer holds keeps the name it had.
        pattern: Matches a secret value, the longest first, so that a value
            which contains another is replaced whole.
        tail_chars: The characters a cut-off secret can end with: output that
            ends with any other character holds back nothing.
    """

    def __init__(self, store_text: str, earlier: dict[str, str]) -> None:
        self.names: dict[str, str] = {}
        assignments = filter(None, map(_parse_env_assignment, store_text.splitlines()))
        for name, value in sorted(assignments):
            if _is_secret(name, value):
                self.names.setdefault(value, name)
        self.names = earlier | self.names
        values = sorted(self.names, key=len, reverse=True)
        self.pattern = re.compile("|".join(map(re.escape, values)))
        self.tail_chars = frozenset("".join(value[:-1] for value in values))

    def name(self, match: re.Match[str]) -> str:
        """Return the variable name that replaces the secret value *match* found."""
        return self.names[match.group()]

    def redact(self, text: str) -> str:
        """Return *text* with every secret value replaced by its variable's name."""
        return self.pattern.sub(self.name, text) if self.names else text

    def split(self, text: str) -> tuple[str, str]:
        """Return *text* redacted up to the end that may open a secret, and that end.

        *text* is the beginning of an output still arriving.  Its end may open a
        secret when it is a proper prefix of a secret value, which the rest of
        the output can complete; it is returned as it is, to be split again with
        what arrives next.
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

        ``len(text)`` when no rest is a proper prefix of a secret value.
        """
        held = len(text)
        if not text or text[-1] not in self.tail_chars:
            return held
        for value in self.names:
            at = text.find(value[0], max(start, len(text) - len(value) + 1), held)
            while at != -1 and not value.startswith(text[at:]):
                at = text.find(value[0], at + 1, held)
            if at != -1:
                held = at
        return held


_stores: dict[str, tuple[tuple[int, int, int] | None, _Secrets]] = {}
"""The last reading of each key store, by its path, under the state of the file it was read from.

One entry per store (the machine's, each guest's): the runs of two users
that take turns do not make each other's store forget what it held.
"""
_outside_store = _Secrets("", {})
"""The secrets kept elsewhere than in a key store (:func:`add_secrets`)."""
_unions: dict[str, tuple[_Secrets, _Secrets, _Secrets]] = {}
"""By the path of a guest's store: the machine's secrets, the guest's, and the two as one."""
_reading = threading.RLock()
"""Held while a changed store is read and merged into :data:`_stores`.

Reentrant for ``locked_call``: tool results are redacted on the task thread,
where a Stop injection can land right after a plain ``with`` took the lock
(CPython 3.14 has a check point there) and leave it held for good, with every
later tool result of the daemon waiting on it.
"""


def _secrets() -> _Secrets:
    """Return the secrets to replace in the output of the caller's run.

    Those of the caller's key store (:func:`_store_secrets`); in a guest
    context those of the machine's store too, as one set that is built
    again only when either store has changed.
    """
    path = api_keys_env_path()
    own = _store_secrets(path)
    if user_context.current() is None:
        return own
    with user_context.use(None):
        machine = _store_secrets(api_keys_env_path())
    held = _unions.get(str(path))
    if held is None or held[0] is not machine or held[1] is not own:
        held = _unions[str(path)] = (machine, own, _Secrets("", machine.names | own.names))
    return held[2]


def _store_secrets(path: Path) -> _Secrets:
    """Return the secrets of the key store at *path*, read again only when the file has changed.

    A call costs one ``stat``.  The store is read again when its modification
    time, size or inode differs from those of the last reading (a save replaces the
    file, so the inode tells two saves within one tick of the clock apart), which is
    how a key saved while the daemon runs is known from the next tool call on.

    What was read from the store stays known while the process lives: a key
    rotated or removed while a command runs is still replaced in what that
    command prints, and a store that goes missing or unreadable keeps the
    secrets last read from it.  A store at another path starts with none.
    Two tool calls that find the store changed read it one after the other,
    each on top of what the one before has published, so neither puts back
    an older reading.
    """
    try:
        stat = path.stat()
        found = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
    except OSError:
        found = None
    state, known = _stores.get(str(path), (None, _outside_store))
    if found is None or found == state:
        return known
    return locked_call(_reading, _read_changed_store, path, found)


def _read_changed_store(path: Path, found: tuple[int, int, int]) -> _Secrets:
    """Return the secrets of the store at *path*, read again unless *found* is the cached state.

    Runs under :data:`_reading`.  *found* is the state of the file now.
    """
    state, known = _stores.get(str(path), (None, _outside_store))
    if found != state:
        try:
            known = _Secrets(_read_user_text(path), known.names)
        except OSError:
            return known
        _stores[str(path)] = (found, known)
    return known


def add_secrets(named: dict[str, str]) -> None:
    """Treat the values of *named* as secrets from now on, like those of the key store.

    For the credentials kept elsewhere than in ``api_keys.env``: the API
    keys of a project (``history.db``, table ``projects``), which a task
    can print with a query of that database or find in the environment
    of its commands.  As for the store, a value under 8 characters and
    the region are left alone, and a value stays a secret while the
    process lives.

    Args:
        named: Variable name to value.
    """
    locked_call(_reading, _add_secrets_locked, named)


def _add_secrets_locked(named: dict[str, str]) -> None:
    """Add the secrets of *named* to what is known of every store; runs under :data:`_reading`."""
    global _outside_store
    secrets = {
        value: name
        for name, value in sorted(named.items(), reverse=True)
        if _is_secret(name, value)
    }
    _outside_store = _with(_outside_store, secrets)
    for path, (state, known) in list(_stores.items()):
        _stores[path] = (state, _with(known, secrets))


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
    event ``history.db`` stores) or handed to the model.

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
    held back while it may open a secret (it is a proper prefix of one), until
    the next piece or :meth:`flush`.  Nothing else waits, and what is shown adds
    up to :func:`redact_secrets` of the whole output.  The store is consulted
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
