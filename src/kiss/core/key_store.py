# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The API keys of a KISS home, sealed: ``api_keys.env.kpq``.

Every KISS home keeps its API keys as a small shell text, one ``export
KEY=value`` line for each (:mod:`kiss.core.user_config` writes and reads
the lines).  This module keeps that text on disk: sealed, so that a copy
of the file (a backup, a synced folder, a paste) tells nothing and a file
that somebody else wrote is not taken for the store.  Whoever has the OS
account of the daemon, or the whole disk with ``keys/`` on it, has the
keys: sealing does not protect against them.

The files, each its owner's alone::

    <home>/api_keys.env.kpq   the store: the text sealed, then the machine's signature of
                              that, then the length of the signature as four bytes
    <home>/api_keys.env       in a machine home the loader: two lines without a secret that
                              a shell reads to get the keys; not there in a guest's store
    <home>/bin/kiss-keys      in a machine home the program the loader runs: it prints the text

The folder says whom a store is sealed to, not the code that asks, and
not the name it was reached by: a link to a folder is that folder.  A
folder ``users/<slug>/store`` of a machine home that has keys is the
store of the guest ``<slug>`` (:mod:`kiss.server.user_store`): the text
is sealed to that guest's key (:func:`kiss.core.machine_keys.user_key`)
under the context ``kiss-api-keys|<slug>`` and signed under
``kiss-api-keys-sig|<slug>``, so it opens in that guest's folder only and
is gone for good with the guest's key.  Any other folder is a machine
home: its text is sealed to the machine's key in ``keys/`` of that
folder, the contexts without a slug.  The daemon and a helper program it
starts with ``KISS_HOME`` naming a guest's store so read and write the
same file the same way; a rule that went by the calling code would have
the helper make keys of its own in the guest's store.
:mod:`kiss.core.pqc` does the cryptography and names the algorithms.

``api_keys.env`` may still hold keys as plain text: an older release
wrote them there, ``./rsorcar`` copies them there to a machine it sets
up, and somebody may write a line by hand.  :func:`read` gives the
sealed text and then those lines, so of two values of a variable the
plain one counts; :func:`write` seals what it is given and puts the
loader in the file's place (in a guest's store the file goes), and
:func:`seal_plain` does that for a store nobody is changing.  The
loader's lines end in :data:`LOADER_TAG` and are never part of the text,
whichever home wrote them; a line that sets a variable is nobody's
loader, whatever its comment ends in.

An ``api_keys.env`` that is a link to a file is a store its user keeps
elsewhere, for other programs or machines to read: it is read like any
plain text and never sealed or replaced (:class:`SealError`), so it is
written where it lives, as it always was.  One such link is to a sealed
store all the same: a link to the ``api_keys.env`` of another home, the
way two homes share their keys.  Once that home has sealed its store the
file is its loader and the keys are in the sealed file beside it: they
are read there, and a write seals the text there, with that home's keys.
While a link names a file, the store is what it names and nothing else:
a sealed file that the linking home has from before is neither read nor
changed, so no key leaves it for a file kept elsewhere or for another
home.  A link that names no file is no store: it is not
followed, and gives way to the loader as a file does.  A link into a
guest's store is such a link most of the time, and always once that
store is sealed: the folder is there only while the guest is at work,
and has no ``api_keys.env`` then.

The files of a store are read in one place (:func:`_snapshot`), as one
moment had them, and the text is worked out from what was read there,
for whoever asks: the daemon, the program a shell runs, the redactor of
tool output (:func:`state`, :func:`readable`).  So a link is followed
or not for all of them alike, and what one of them keeps for a state of
the files is the text of that state.  A named pipe in the place of
``api_keys.env`` is read as a file is, as it always was: once, when its
writer writes.

A shell gets the keys as it always did, by reading ``api_keys.env``::

    [ -f "$HOME/.kiss/api_keys.env" ] && . "$HOME/.kiss/api_keys.env"

The loader in that file evaluates what ``bin/kiss-keys export --sealed``
prints: the sealed lines.  The lines under the loader the shell reads
itself, so that each is run once.  If the program fails, it has said
why, and the reading of the file ends there with the status 1.  The
program names the Python and the source tree of the daemon that wrote
it, and is written again when either has changed; its home is the one it
lies in, wherever that was moved to.  The shell that runs it may stand
in any folder, a repository somebody else wrote among them, so Python is
told not to look for modules there (``-P``): what the shell evaluates is
printed by this module and no other.  It loads this module and little
else, which is why this module imports neither the settings nor
:mod:`kiss.core.utils`.  ``kiss-keys export`` is the same program for a
checkout (``uv run kiss-keys export``), and prints the whole text.

Reading makes nothing: a home without keys cannot open a store, and gets
no keys for trying.  A store that is there and does not open (it is not
what this machine signed, the machine's keys are gone or not private) is
an ``OSError`` that says so, and :func:`write` is never reached by code
that read first, so such a store is not replaced.  A store that cannot
be sealed (the ``cryptography`` of the machine has no ML-KEM, its keys
are damaged or open to other accounts, the store is kept elsewhere
behind a link) gets :class:`SealError`; the caller then writes the plain
file as it did before.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import os
import re
import shlex
import stat
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

from kiss.core import pqc
from kiss.core.locked import locked_call
from kiss.core.machine_keys import (
    MachineKeys,
    close_to_others,
    holding_keys,
    holds_keys,
    keys_lock,
    machine_keys,
    replace_durably,
    stage_durably,
    user_key,
    write_durably,
)

SEALED_FILE = "api_keys.env.kpq"
"""Basename of the sealed key store in a KISS home."""

PLAIN_FILE = "api_keys.env"
"""Basename of the file a shell reads for the keys: the loader, or keys not sealed yet."""

LOADER_TAG = "# kiss-keys loader"
"""What every line of a loader ends in: such a line is no part of a store's text."""

_ASSIGNMENT = re.compile(r"\s*(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*=")
"""How a line that sets a variable begins.  No loader has such a line."""

_LOOKS = 100
"""How often the files of a store are looked at again before one that keeps changing is given up."""

FileState = tuple[bool, int, int, int] | None
"""Whether a file is a regular one, its time, size and inode; ``None`` for one that is not there."""

Held = bytes | OSError | None
"""What a file of a store holds: ``None`` if it is not there, the error if it cannot be read."""

State = tuple[Path, tuple[Held, ...]]
"""A key store as one moment had it: its plain file, and what each of its files held."""

Pipe = tuple[int, int, int]
"""What tells one named pipe from another: its device, its inode number, its change time."""

_PIPES: dict[Path, tuple[Pipe, bytes]] = {}
"""What this process read from the pipe in the place of a plain file, by that file's path.

A pipe gives its text once, to the reading its writer wrote for, and one start of the
daemon reads the store three times: a reading after the first waited at the pipe for a
writer that had gone, for good.  While that pipe stays in place, the text it gave is
taken from here instead (:func:`_piped`), under :data:`_PIPES_LOCK`.
"""

_PIPES_LOCK = threading.RLock()

_TURNS: dict[Path, threading.RLock] = {}
"""The lock one reader at a time holds while it reads the pipe at a plain file, by its path.

Two readers that came to one pipe together shared what its writer wrote, a part each, and
a reader that had looked before the other one read opened a pipe that had given its text.
The second reader waits here instead and takes what the first one got (:func:`_read`).
Filled under :data:`_PIPES_LOCK`.
"""


class SealError(OSError):
    """A key store cannot be sealed: the machine has no usable keys, or the store is a link."""


def read(home: Path, plain: Path | None = None) -> str:
    """Return the text of the key store of *home*; ``""`` for a home that has none.

    What is sealed in ``api_keys.env.kpq``, then the lines of
    ``api_keys.env`` that are not a loader's.  A writer changes one of
    the files after the other, so a reader that takes no lock could
    put together what no moment had on disk: no key at all, between a
    save that moved the keys to the plain file and one that sealed
    them again.  The files are therefore looked at again after the
    reading (:func:`_snapshot`) and read again unless they are still
    the files that were read: a writer replaces a file and never
    changes one, so files that have stayed were read as one moment had
    them.  They are kept open meanwhile (:func:`_seen`), so that no
    file a writer makes can pass for one of them.

    Args:
        home: A KISS home: the machine's, or a guest's store.
        plain: The file that a lock of the caller's named for
            ``api_keys.env`` of *home*; without it a link in that
            file's place is followed here (:func:`_files`).

    Raises:
        OSError: A sealed store is there and cannot be opened here, a
            file of the store cannot be read, or the store kept
            changing while it was read.
    """
    text, unread = _settled_text(_files(home, plain)[1])
    if unread:
        raise unread[0]
    return text


def state(home: Path) -> State:
    """Return the key store of *home* as one moment had it: its files, and what they hold.

    For a caller that keeps what it has read
    (:mod:`kiss.core.secret_redaction`): a store in the state it was in
    has the text it had (:func:`readable`), and nothing sealed is
    opened to tell.  What a file looks like does not tell that: two
    saves of keys as long as each other can leave a file with the size,
    the time and the inode number of the one before them.

    Args:
        home: A KISS home: the machine's, or a guest's store.

    Returns:
        The plain file of the store, and what each of its files holds:
        its bytes, ``None`` for one that is not there, the error for
        one that cannot be read (which no later state equals).
    """
    file = _files(home, None)[1]
    return file, _snapshot(file)


def readable(found: State) -> tuple[str, bool]:
    """Return what can be read of a key store in the state *found*, and whether that is all of it.

    For a caller that has to know every key a shell or a command may
    show (:mod:`kiss.core.secret_redaction`): a part of the store that
    does not open keeps back the keys in it and no others.  No file of
    the store is read here, so the text is that of *found* whatever a
    save has made of the files since.

    Args:
        found: A store as :func:`state` returned it.
    """
    text, unread = _text(*found)
    return text, not unread


def sealed_beside(file: Path) -> Path | None:
    """Return the sealed file that is part of the store whose plain file is *file*.

    An ``api_keys.env``, of this home or of the home that a link names,
    has its sealed file beside it.  A file of another name is a store
    kept elsewhere as plain text, and no sealed file is part of it.

    Args:
        file: The file that ``api_keys.env`` of a home is, or names as a link.

    Returns:
        The path of the sealed file, there or not; ``None`` for a store kept elsewhere.
    """
    return file.with_name(SEALED_FILE) if file.name == PLAIN_FILE else None


def write(home: Path, text: str, plain: Path | None = None) -> None:
    """Seal *text* as the key store of *home* and let no plain copy of it stay.

    The program a shell runs for the keys and the loader are made
    ready first, then the sealed file is replaced, and last the loader
    takes the place of ``api_keys.env`` (a machine home) or that file
    is deleted (a guest's store): a call that cannot write one of the
    three has changed nothing of the store, and a machine that stops
    in between has the keys in both files.  A machine home without
    keys gets them here.  Behind a link to the ``api_keys.env``
    of another home with a sealed store the text is sealed in that
    home, and nothing of *home* changes.

    The text is sealed and the sealed file put in place under the lock
    of the machine's keys (:func:`kiss.core.machine_keys.holding_keys`),
    with the keys the machine has then: their renewal
    (``src/kiss/scripts/renew_machine_keys.py``) carries over to new
    keys what it finds, under that lock, so a save comes before it and
    is carried over, or after it and is sealed to the new keys.  A
    guest's key pair is read under that lock too, and made there for a
    store that has none yet: the renewal seals a guest's seed to the
    new keys before it puts them in place, so the keys of the moment
    do not tell, before the lock is held, whether the pair is sound.

    Args:
        home: A KISS home: the machine's, or a guest's store.
        text: The whole text of the store.
        plain: As for :func:`read`.

    Raises:
        SealError: This machine cannot seal, or ``api_keys.env`` is a
            link to a file kept elsewhere; nothing was written.
        OSError: A file cannot be written.
    """
    home, file = _files(home, plain)
    store = file.parent
    if file.name != PLAIN_FILE or (store != home and not (store / SEALED_FILE).exists()):
        raise SealError(
            f"{home / PLAIN_FILE} is a link to a file: a store kept elsewhere is not sealed"
        )
    root, folder = _owner(store)
    keys = root / "keys"
    with _sealing(store):
        # Before the lock, whose file goes into the machine home: that is made private
        # first, and a machine that cannot seal gets no file.
        machine = machine_keys(keys)
    with holding_keys(keys):
        with _sealing(store):
            if not holds_keys(keys, machine):  # renewed since: the new ones stay under the lock
                machine = machine_keys(keys)
            public = machine.seal.public if folder is None else user_key(folder, machine).public
        seal_context, sign_context = _contexts(folder)
        sealed = pqc.seal(public, text.encode("utf-8", errors="surrogateescape"), seal_context)
        signature = pqc.sign(machine.sign, sealed, sign_context)
        _publish(store, folder, [sealed, signature, len(signature).to_bytes(4, "big")])


@contextlib.contextmanager
def _sealing(store: Path) -> Iterator[None]:
    """Run the block that reads or makes the keys the key store in *store* is sealed with.

    What says there that this machine cannot seal is a ``SealError``.
    A save takes the lock it seals under and writes its files outside
    such a block: where one of those is denied, that is an ``OSError``
    as it is, and the caller keeps no plain copy of the keys for it.
    """
    try:
        yield
    except (pqc.Unavailable, pqc.Tampered, PermissionError) as error:
        raise SealError(f"this machine cannot seal {store / SEALED_FILE}: {error}") from error


def seal_plain(home: Path, plain: Path | None = None) -> None:
    """Seal what the key store of *home* still holds as plain text; renew its loader.

    For a store nobody is changing: the machine's when its daemon
    starts, a guest's when it is opened.  A home with nothing sealed
    and nothing to seal is left alone, and gets no keys.  So is a store
    behind a link: one kept elsewhere, which its user wants as it is,
    and one of another home, which that home looks after.

    Args:
        home: A KISS home: the machine's, or a guest's store.
        plain: As for :func:`read`.

    Raises:
        SealError: This machine cannot seal; the plain text stays.
        OSError: The store cannot be read or written.
    """
    home, file = _files(home, plain)
    if file != home / PLAIN_FILE:
        return
    held = _snapshot(file)
    lines = held[-1]
    if isinstance(lines, OSError):
        raise lines
    if lines and _plain_lines(lines):
        text, unread = _text(file, held)
        if unread:
            raise unread[0]
        write(home, text, file)
    elif held[0] is not None:
        _publish(home, _owner(home)[1], None)


def renew(home: Path, old: MachineKeys, new: MachineKeys) -> str:
    """Carry the sealed store of *home* over from the machine keys *old* to the keys *new*.

    For a machine that gets new keys
    (:mod:`kiss.scripts.renew_machine_keys`): what *old* signed is
    signed by *new*, and the text of a machine home, which is sealed to
    the machine's key, is sealed to the one of *new*.  A guest's text
    stays sealed to the guest's key.  ``keys/`` of the machine home is
    not read, so a store is carried over before *new* takes the place
    of *old* there.

    Args:
        home: A KISS home: the machine's, or a guest's open store.
        old: The keys the store was sealed with.
        new: The keys it opens with from here on.

    Returns:
        Why the store was left as it is: *old* did not sign it, or
        does not open it.  Empty when it was carried over, now or by
        a renewal that was cut short, and for a home with no sealed
        store.

    Raises:
        OSError: The sealed file cannot be read or written.
    """
    home = Path(os.path.realpath(home))
    path = home / SEALED_FILE
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return ""
    folder = _owner(home)[1]
    seal_context, sign_context = _contexts(folder)
    signature = data[-4 - int.from_bytes(data[-4:], "big") : -4]
    sealed = data[: max(len(data) - len(signature) - 4, 0)]
    try:
        if pqc.verify(new.sign.public, sealed, signature, sign_context):
            return ""
        if not pqc.verify(old.sign.public, sealed, signature, sign_context):
            raise pqc.Tampered("the keys that are replaced did not sign it")
        if folder is None:
            text = pqc.unseal(old.seal, sealed, seal_context)
            sealed = pqc.seal(new.seal.public, text, seal_context)
    except pqc.Tampered as error:
        return f"{path}: {error}"
    signature = pqc.sign(new.sign, sealed, sign_context)
    write_durably(path, [sealed, signature, len(signature).to_bytes(4, "big")])
    return ""


def _files(home: Path, plain: Path | None) -> tuple[Path, Path]:
    """Return the folder *home* is, and the file that holds the plain text of its store.

    The folder by its own name, not by a link to it.  The file is
    ``api_keys.env`` in it, or the file that a link in its place names:
    a store kept elsewhere, or the loader of another home.  *plain* is
    that file as a lock of the caller's named it, and no link is
    followed again for it: pointed elsewhere since the lock was taken,
    the link names a file that the caller has not locked.

    The link is resolved once, and what it names is the file only if
    that is a regular file: asked of the place twice, a link could be
    put there between the asking and the resolving, and its pipe be
    taken for the file.
    """
    home = Path(os.path.realpath(home))
    if plain is not None:
        return home, Path(os.path.realpath(plain.parent)) / plain.name
    link = home / PLAIN_FILE
    named = Path(os.path.realpath(link))
    return home, named if named != link and named.is_file() else link


def _store_files(file: Path) -> list[Path]:
    """Return the files that the store with the plain file *file* is read from, *file* last."""
    sealed = sealed_beside(file)
    return [file] if sealed is None else [sealed, file]


def _snapshot(file: Path, plain: bool = True) -> tuple[Held, ...]:
    """Return what each file of the store with the plain file *file* holds, as one moment had them.

    The one place where the files of a store are read
    (:func:`_store_files`): the sealed file, then the plain one, each
    opened once for its state and for what it holds (:func:`_seen`).
    A writer changes one of them after the other (:func:`read`), so
    they are looked at again afterwards, and one that is no longer the
    file that was read is read again (:func:`_again`), until a look
    finds them all as they were read.  Each was then one and the same
    from its reading until that look, which began after the last
    reading: that moment had on disk what is returned.  A file read
    stays open meanwhile, so that a file found in the state it was
    read in is the file that was read.

    What is no regular file is read once while it stays in place: a
    pipe in the place of ``api_keys.env`` gives what it has once,
    whatever a save makes of the sealed file meanwhile, and to this
    process only once (:data:`_PIPES`).

    A store that every one of :data:`_LOOKS` looks found changed is
    given up: each of its files then holds the error that says so,
    like a file that cannot be read.  A save takes far longer than a
    look, so changes that many times in a row are not the saves of
    keys, and no reader goes on for as long as they last.

    Without *plain* the plain file is not opened, and holds ``None``:
    for a caller that wants the sealed text alone (``export --sealed``),
    which a pipe there with no writer would keep waiting.
    """
    files = _store_files(file)
    unread = () if plain else (None,)
    files = files[: len(files) - len(unread)]
    with contextlib.ExitStack() as kept:
        opened = [kept.enter_context(contextlib.ExitStack()) for _ in files]
        seen = [_seen(path, path == file, slot) for path, slot in zip(files, opened, strict=True)]
        for _ in range(_LOOKS):
            again = [
                _again(path, path == file, was, slot)
                for path, was, slot in zip(files, seen, opened, strict=True)
            ]
            if not any(again):
                return (*(held for _, held in seen), *unread)
            seen = [now or was for now, was in zip(again, seen, strict=True)]
    busy = OSError(errno.EBUSY, "The key store keeps changing", str(file))
    return (busy,) * len(files) + unread


def _seen(path: Path, plain: bool, kept: contextlib.ExitStack) -> tuple[FileState, Held]:
    """Return the state of the file *path* of a store and what it holds; *plain* for its plain file.

    Both are those of one file, opened once for them.  A look at a
    path and a reading of it find two files if a save comes between
    them: plain text read between two looks that found no file there
    would be kept as if nothing had changed, after the save that
    sealed it and took the file away.  The file stays open until
    *kept* is closed, and so keeps its inode number to itself: the
    number of a deleted file is given to the next file made, which a
    save may write with the same size within the same tick of the file
    system's clock.  (Not on Windows, where a file that is open cannot
    be replaced: a replace under way is waited out there, and the
    state is that of the path.)  The file that *kept* held open
    before, the one this path was read from last, is closed first.

    What a file holds is ``None`` if it is not there and the error if
    it cannot be read; such a file has no state, for there is none to
    take from it (:func:`_again`).  A link in the place of the plain file is not
    followed: the one that named a file was followed when the store's
    file was found (:func:`_files`).  What a link names only now is not
    that file, and what is no file is no part of a store: a pipe behind
    a link would keep every reader waiting for a writer.  The opening
    itself refuses the link (``O_NOFOLLOW``), so a link put in place
    after a look is refused too.

    A pipe in the place of the plain file that this process has read
    is not opened again: it holds what it gave then (:func:`_piped`).
    One reader of the process reads it at a time (:data:`_TURNS`).
    """
    kept.close()
    try:
        if os.name == "nt":  # pragma: no cover - Windows lets a reader see a replace under way
            from kiss.core.utils import read_bytes_waiting_for_writer

            if plain and os.path.islink(path):
                return _file_state(path, False), None
            return _file_state(path, True), read_bytes_waiting_for_writer(path)
        if plain and _pipe(os.lstat(path)) is not None:
            turn = locked_call(_PIPES_LOCK, _TURNS.setdefault, path, threading.RLock())
            return locked_call(turn, _read, path, plain, kept)
        return _read(path, plain, kept)
    except FileNotFoundError:
        return None, None
    except OSError as error:
        if plain and error.errno == errno.ELOOP:  # a link: its own state, nothing read
            return _file_state(path, False), None
        return None, error


def _read(path: Path, plain: bool, kept: contextlib.ExitStack) -> tuple[FileState, Held]:
    """Open the file *path* and read it: the reading of :func:`_seen`, with its arguments.

    For a pipe at the plain file, under the turn of its path: the look
    for what it gave, its opening, the reading and the keeping of its
    text are one step, so the next reader finds the text and the pipe
    is not opened for a writer that has gone.

    Raises:
        OSError: The file is not there, is a link, or cannot be read.
    """
    if plain:
        status = os.lstat(path)
        given = locked_call(_PIPES_LOCK, _piped, path, _pipe(status), None)
        if given is not None:
            return _state(status), given
    file = kept.enter_context(open(path, "rb", opener=_open_no_link if plain else None))
    state, data = _state(os.fstat(file.fileno())), file.read()
    read = _pipe(os.fstat(file.fileno())) if plain else None
    if read is None:
        return state, data
    # Asked after the reading: a pipe has the time of its last writer.
    return state, locked_call(_PIPES_LOCK, _piped, path, read, data)


def _pipe(status: os.stat_result) -> Pipe | None:
    """Return what tells the named pipe with the status *status* from another; ``None`` for no pipe.

    The change time is part of it: the inode number of a pipe that was
    taken away is given to the next one made.
    """
    if not stat.S_ISFIFO(status.st_mode):
        return None
    return status.st_dev, status.st_ino, status.st_ctime_ns


def _piped(path: Path, pipe: Pipe | None, data: bytes | None) -> bytes | None:
    """Return what this process read from the pipe *pipe* at the plain file *path*, if anything.

    *pipe* is what the path holds (``None`` for no pipe).  What was
    read from another pipe there is forgotten: its text is no part of
    the store any more.  *data* is what a reading of *pipe* has just
    found, ``None`` for a look before one.  It is kept as the pipe's
    text unless a reading with text is kept already: of two readers
    waiting at one pipe, one gets what the writer wrote and the other
    nothing, and both return the text.  Called under
    :data:`_PIPES_LOCK`.
    """
    kept = _PIPES.get(path)
    if kept is not None and kept[0] != pipe:
        del _PIPES[path]
        kept = None
    if pipe is not None and data is not None and (kept is None or not kept[1]):
        _PIPES[path] = kept = (pipe, data)
    return kept[1] if kept is not None else None


def _open_no_link(path: str, flags: int) -> int:
    """Open *path* with *flags* as :func:`open` does, refusing a link in its place (``ELOOP``).

    As the opener of :func:`open`, which closes the descriptor when no
    file can be made of it (a folder).
    """
    return os.open(path, flags | os.O_NOFOLLOW)


def _again(
    path: Path, plain: bool, was: tuple[FileState, Held], kept: contextlib.ExitStack
) -> tuple[FileState, Held] | None:
    """Return what a new reading of the file *path* of a store finds; ``None`` if it is as *was*.

    *was* is what :func:`_seen` found.  The file is told by its state,
    and is read again if it is another now: whatever that reading
    finds, the same as before even, the other files were looked at
    before it and are looked at again.  A file that could not be read
    has no state of its own: the state of its path would be that of
    whatever lies there when it is asked for, a file that a save has
    put in place since as well.  Such a file is read again to tell,
    and stays if it cannot be read now either, for the same reason: a
    save puts in place what the owner of the store can read, so what
    failed twice is one file.  What that reading finds otherwise is
    what the file holds now, and is kept: a pipe that has taken the
    file's place gives it once.
    """
    state, held = was
    if not isinstance(held, OSError):
        return None if _file_state(path, not plain) == state else _seen(path, plain, kept)
    now = _seen(path, plain, kept)
    again = now[1]
    same = isinstance(again, OSError) and (type(again), again.errno) == (type(held), held.errno)
    return None if same else now


def _file_state(path: Path, follow: bool) -> FileState:
    """Return the state of what is at *path*, a link itself without *follow*; ``None`` for nothing.

    The plain file of a store is looked at as it is read, without
    following a link in its place (:func:`_seen`).
    """
    try:
        return _state(os.stat(path, follow_symlinks=follow))
    except OSError:
        return None


def _state(status: os.stat_result) -> FileState:
    """Return what tells the file with the status *status* from one that replaced it, or changed.

    Its inode number while it is open (:func:`_seen`), and its size and
    time for a file changed as it lies.  What is no regular file is
    told by its number alone: a pipe in the place of ``api_keys.env``
    has the time of its last writer, so it looks changed once it was
    read, and cannot be read again to see.
    """
    if stat.S_ISREG(status.st_mode):
        return True, status.st_mtime_ns, status.st_size, status.st_ino
    return False, 0, 0, status.st_ino


def _text(file: Path, held: tuple[Held, ...], plain: bool = True) -> tuple[str, list[OSError]]:
    """Return the text of a store from what its files held, and why parts of it are missing.

    *held* is the store with the plain file *file* as :func:`_snapshot`
    read it.  What is sealed beside *file* (:func:`sealed_beside`) is
    opened, then come the plain lines of *file*: without *plain* the
    sealed text alone.  A part that could not be read, or cannot be
    opened, leaves its error instead of its text.  No file of the
    store is read here: the text is that of *held*, of no later moment.
    """
    text, unread = "", list[OSError]()
    parts = list(zip(_store_files(file), held, strict=True))
    for path, data in parts if plain else parts[:-1]:
        if isinstance(data, bytes):
            try:
                text = _joined(text, _plain_lines(data) if path == file else _unsealed(path, data))
            except OSError as error:
                data = error
        if isinstance(data, OSError):
            unread.append(data)
    return text, unread


def _settled_text(file: Path, plain: bool = True) -> tuple[str, list[OSError]]:
    """Return the text of the store with the plain file *file*, and why parts of it are missing.

    What :func:`_text` makes of :func:`_snapshot`, both with *plain*.
    A store that does not open may be one whose machine keys are being
    renewed (``src/kiss/scripts/renew_machine_keys.py``): it is carried
    over to the new keys a moment before they take the place of the
    old ones, and in between the home has no keys in place.  So the
    renewal is waited for (it holds the lock of the keys), and the
    store is read once more.  A home that never had that lock has had
    no keys made or renewed: nothing is waited for, and no lock file
    is made, for reading makes nothing.  Nor is a lock waited for that
    cannot be taken (a home that is read-only here): the second
    reading tells what the store is like.
    """
    text, unread = _text(file, _snapshot(file, plain), plain)
    keys = _owner(file.parent)[0] / "keys"
    if unread and keys_lock(keys).exists():
        with contextlib.suppress(OSError), holding_keys(keys):
            pass
        text, unread = _text(file, _snapshot(file, plain), plain)
    return text, unread


def _joined(first: str, second: str) -> str:
    """Return the text *first* and then *second*, which begins a line of its own."""
    return first + ("\n" if first and second and not first.endswith("\n") else "") + second


def _owner(home: Path) -> tuple[Path, Path | None]:
    """Return the machine home whose keys guard the store of *home*, and the guest's folder.

    The folder is ``None`` for a machine home, which guards its own
    store.  A guest's store is ``users/<slug>/store`` of a machine home
    that has keys; the folder is that ``users/<slug>``.  A machine home
    has keys as well while they are away: a renewal has moved them and
    not yet put the new ones in their place.  The lock file of its keys
    tells such a home: whoever makes or moves keys leaves it there
    (:func:`kiss.core.machine_keys.keys_lock`).  Taken for a machine
    home of its own meanwhile, a guest's store would get keys made
    inside it, and be sealed to those.
    """
    users = home.parent.parent
    keys = users.parent / "keys"
    if (
        home.name == "store"
        and users.name == "users"
        and ((keys / "machine.kem").exists() or keys_lock(keys).exists())
    ):
        return users.parent, home.parent
    return home, None


def _contexts(folder: Path | None) -> tuple[bytes, bytes]:
    """Return the contexts a store is sealed and signed under: with the slug of a guest's."""
    name = b"" if folder is None else folder.name.encode()
    return b"kiss-api-keys|" + name, b"kiss-api-keys-sig|" + name


def _unsealed(path: Path, data: bytes) -> str:
    """Return the text sealed in *data*, which the sealed file *path* of a home holds.

    The signature is checked before anything is opened, and no key is
    made: a home without the key has not sealed the file.

    Raises:
        OSError: *data* cannot be opened here.
    """
    root, folder = _owner(path.parent)
    seal_context, sign_context = _contexts(folder)
    signature = data[-4 - int.from_bytes(data[-4:], "big") : -4]
    sealed = data[: max(len(data) - len(signature) - 4, 0)]
    try:
        machine = machine_keys(root / "keys", make=False)
        if not pqc.verify(machine.sign.public, sealed, signature, sign_context):
            raise pqc.Tampered("it is not what this machine signed for this home")
        key = machine.seal if folder is None else user_key(folder, machine, make=False)
        text = pqc.unseal(key, sealed, seal_context)
    except FileNotFoundError as error:
        why = f"the key it is sealed to is not there ({error.filename})"
        raise OSError(f"{path} cannot be opened: {why}") from error
    except (pqc.Unavailable, ValueError, OSError) as error:
        raise OSError(f"{path} cannot be opened: {error}") from error
    return text.decode("utf-8", errors="surrogateescape")


def _plain_lines(data: bytes) -> str:
    """Return the lines of *data*, which an ``api_keys.env`` holds, that are not a loader's.

    Read as text always was: bytes that are not UTF-8 are kept, and
    every line end is a line feed.  A line that sets a variable is
    kept whatever it ends in.
    """
    text = data.decode("utf-8", errors="surrogateescape").replace("\r\n", "\n").replace("\r", "\n")
    return "".join(
        line
        for line in text.splitlines(keepends=True)
        if not line.rstrip("\n").endswith(LOADER_TAG) or _ASSIGNMENT.match(line)
    )


def _publish(home: Path, folder: Path | None, parts: list[bytes] | None) -> None:
    """Put the files of the sealed store of *home* in place; *parts* is its new sealed file.

    Without *parts* the sealed file stays, and what a shell reads is
    renewed.  In a machine home that is the loader in the place of
    ``api_keys.env`` and the program it runs in ``bin/``, each written
    only when it is not what it should be; ``bin/`` may be there for
    other programs, and other accounts lose the right to change what
    is in it.  Whatever can fail is done before the sealed file is
    replaced: the program is put in place and the loader written
    beside ``api_keys.env``, whose place it takes after the sealed
    file has changed (:func:`write`).  In a guest's store (*folder* is
    not ``None``) no shell reads the file, and it goes.  So it does in
    a home whose path holds a line break: its loader would be more
    than its two lines.  The file is never a link to a file here
    (:func:`_files`): a link that names nothing is replaced as a file
    is.  A folder in its place would stop that last step, and stops
    the first.
    """
    plain = home / PLAIN_FILE
    if plain.is_dir() and not plain.is_symlink():
        raise IsADirectoryError(errno.EISDIR, "A folder is in the place of the file", str(plain))
    launcher = home / "bin" / "kiss-keys"
    loads = folder is None and len(str(launcher).splitlines()) == 1
    loader = None
    if loads:
        launcher.parent.mkdir(mode=0o700, exist_ok=True)
        close_to_others(launcher.parent, os.stat(launcher.parent), 0o022)
        program = _staged(launcher, _launcher_text())
        if program is not None:
            replace_durably(program, launcher)
        os.chmod(launcher, 0o700)
        loader = _staged(plain, _loader_text(home))
    try:
        if parts is not None:
            write_durably(home / SEALED_FILE, parts)
    except BaseException:
        if loader is not None:
            loader.unlink(missing_ok=True)
        raise
    if loader is not None:
        replace_durably(loader, plain)
    elif not loads:
        plain.unlink(missing_ok=True)


def _staged(path: Path, text: str) -> Path | None:
    """Return a file that holds *text* to take the place of *path*; ``None`` if *path* is in order.

    In order is a file of its own, its owner's alone, that holds
    *text*.  The file returned is on disk, beside *path*
    (:func:`kiss.core.machine_keys.stage_durably`).
    """
    data = text.encode("utf-8", errors="surrogateescape")
    try:
        status = os.lstat(path)
        private = os.name == "nt" or not status.st_mode & 0o077  # Windows has no such bits
        in_order = stat.S_ISREG(status.st_mode) and private and path.read_bytes() == data
    except OSError:
        in_order = False
    return None if in_order else stage_durably(path, [data])


def _launcher_text() -> str:
    """Return the ``sh`` program that prints the text of the key store of the home it lies in.

    It runs this module with the Python and from the source tree of
    the process that writes it, whatever the shell that calls it has
    in its environment and whatever lies in the folder it stands in:
    ``-P`` keeps that folder off the module path, where ``-m`` would
    put it first.  Its home is not written into it but found from the
    program itself, two folders up (:func:`_files` follows a link to
    the program as well): a home that was moved or copied prints its
    own keys, not those of the place it came from.
    """
    source = Path(__file__).resolve().parents[2]
    return (
        "#!/bin/sh\n"
        "# Prints the API keys sealed in the home this file lies in, as the shell text they are"
        " kept as (kiss.core.key_store).\n"
        f"PYTHONPATH={shlex.quote(str(source))} exec {shlex.quote(sys.executable)}"
        ' -P -m kiss.core.key_store "$@" --home "$0/../.."\n'
    )


def _loader_text(home: Path) -> str:
    """Return the two lines ``api_keys.env`` of the machine home *home* holds once it is sealed.

    The second evaluates the sealed lines, which the program prints.
    If the program fails, what is evaluated is ``return 1``: the shell
    stops reading the file there, with that status.
    """
    launcher = shlex.quote(str(home / "bin" / "kiss-keys"))
    return (
        f"# The API keys of this home are sealed in {SEALED_FILE}; the next line loads them"
        f" into the shell that reads this file.  {LOADER_TAG}\n"
        f"eval \"$(sh {launcher} export --sealed || printf '\\nreturn 1\\n')\"  {LOADER_TAG}\n"
    )


def main() -> None:
    """Print the text of a key store for a shell to read: ``kiss-keys export [--home DIR]``.

    The lines are those the store keeps, ``export KEY=value`` for each
    key.  Without ``--home`` the store is the one of this machine's
    home.  With ``--sealed`` the lines of ``api_keys.env`` are left
    out: for the loader in that file, whose shell reads them itself.
    A store that cannot be opened is one line on the standard error
    and the exit status 1.
    """
    parser = argparse.ArgumentParser(
        prog="kiss-keys", description="Print the API keys of a KISS home as shell text."
    )
    parser.add_argument("command", choices=["export"], help="print the keys")
    parser.add_argument("--home", type=Path, help="the KISS home (default: this machine's)")
    parser.add_argument(
        "--sealed", action="store_true", help="print the sealed keys only, not api_keys.env"
    )
    arguments = parser.parse_args()
    home = arguments.home
    if home is None:
        from kiss.core.config import machine_home

        home = machine_home()
    plain = not arguments.sealed
    text, unread = _settled_text(_files(home, None)[1], plain)
    if unread:
        sys.exit(f"kiss-keys: {unread[0]}")
    sys.stdout.buffer.write(text.encode("utf-8", errors="surrogateescape"))


if __name__ == "__main__":
    main()
