# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The machine's own key pairs, ``keys/`` of the machine home, and the private files around them.

A machine has two post-quantum key pairs (:mod:`kiss.core.pqc` names the
algorithms): one opens what was sealed to this machine, the other is
what this machine signs with.  They are under the machine home
(:func:`kiss.core.config.machine_home`), the folder ``0700`` and the
files ``0600``::

    keys/machine.kem         the machine's private seed for unsealing
    keys/machine.kem.pub     its public key
    keys/machine.sig         the machine's private seed for signing
    keys/machine.sig.pub     its public key

All of it is the account's of this process alone.  A machine home that
this module makes is ``0700``.  One that is there must be a folder of
this account: other accounts lose the right to change what is in it,
for whoever can add or rename a name there can put a folder of their
own in the place of the keys.  ``keys/`` and its four files must be
this account's with no right for anybody else, and none of them a
link: keys that another account could have read or planted are not
loaded.

``keys/`` is made with its four files at once by whoever needs it
first, so processes that start together on one machine home end up
with one set of keys, and its name is on disk before the keys are used.

A guest of the machine has a key pair of their own, in their folder
``users/<slug>`` of the machine home (:mod:`kiss.server.user_store`)::

    users/<slug>/store.pub   the user's public key: what is sealed for them is sealed to it
    users/<slug>/store.key   the user's private seed, sealed to the machine's key

The seed is sealed under the context ``kiss-store-key|<slug>``, so it
opens on this machine and in this user's folder only, and whatever was
sealed to the pair is lost for good once ``store.key`` is deleted.

:func:`machine_sign_key` is the signing pair of this process's machine
home, :func:`machine_keys` both pairs of any and :func:`user_key` the
pair of a guest.  The rest is what they are read and written with, for
the code that keeps more private files in a machine home:
:func:`private_home`, :func:`close_to_others`, :func:`require_pair`,
:func:`write_durably` (and its two halves, :func:`stage_durably` and
:func:`replace_durably`), :func:`owner_only` and :func:`sync_folder`.

The settings (:mod:`kiss.core.config`) and :mod:`kiss.core.utils` are
imported where they are used, not when this module is: the program that
prints the API keys for every new shell (:mod:`kiss.core.key_store`)
loads this module, and would take three times as long with them.
"""

from __future__ import annotations

import errno
import logging
import os
import stat
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kiss.core import pqc, singularity
from kiss.core.file_lock import exclusive_file_lock

logger = logging.getLogger(__name__)

_PROBE = b"kiss-key-pair"
"""The context of the empty message that shows whether two halves of a key belong together."""

_NO_LINK = getattr(os, "O_NOFOLLOW", 0)
"""The flag that makes ``os.open`` fail on a symbolic link instead of opening what it names."""

_HELD = threading.local()
"""``locks``: the lock files of machine keys that this thread holds (:func:`holding_keys`)."""

_KEY_FILES = ("machine.kem.pub", "machine.kem", "machine.sig.pub", "machine.sig")
"""The four files of ``keys/``, in the order they are read."""

_SETTLED_NS = 2_000_000_000
"""How long ago the key files must have changed last for their keys to be kept.

A file system stamps a change with the time of its own clock: every
few milliseconds on most, every two seconds on FAT.  A file changed
twice within one tick, with the same size, has the stamps of the first
change.  Keys read that soon after a change are not kept
(:func:`machine_keys`): every change after a kept reading shows.
"""

_Stamps = tuple[tuple[int, int, int, int, int], ...]
"""The revision of the four key files: device, inode, size, and the times of the last
change to the content and to the inode, of each."""


@dataclass(frozen=True)
class MachineKeys:
    """The machine's two key pairs, ``keys/machine.kem`` and ``keys/machine.sig``.

    Attributes:
        seal: The pair that opens what was sealed to this machine.
        sign: The pair this machine signs with.
    """

    seal: pqc.SealKey
    sign: pqc.SignKey


def machine_sign_key() -> pqc.SignKey:
    """Return the signing key pair of this process's machine home, made when it has none.

    ``keys/machine.sig`` and ``keys/machine.sig.pub``: the pair that says
    which machine this is to the machines it is linked with
    (:mod:`kiss.agents.sorcar.machine_channel`).  A home without keys
    gets both of its pairs here, as it does when its first store is
    sealed.

    Raises:
        kiss.core.pqc.Unavailable: This machine cannot make such keys.
        kiss.core.pqc.Tampered: A public key is not the one of its private seed.
        PermissionError: The machine home or its keys are not this
            account's alone.
        OSError: A file of the keys is missing or unreadable.
    """
    from kiss.core.config import machine_home

    return machine_keys(machine_home() / "keys").sign


def _others_can(path: Path, status: os.stat_result, kind: str) -> int:
    """Return the permission bits that accounts other than this one have to *path*, which is ours.

    Windows keeps who may do what with a file elsewhere than in its
    mode: there nothing is looked at, and the answer is none.

    Args:
        path: A file or a folder.
        status: Its ``os.stat_result``: of the link, if it is one.
        kind: What it has to be: ``'file'`` or ``'folder'``.

    Raises:
        PermissionError: It is something else (a link, a pipe), or it
            belongs to another account.
    """
    if os.name == "nt":
        return 0
    is_kind = stat.S_ISDIR if kind == "folder" else stat.S_ISREG
    if not is_kind(status.st_mode) or status.st_uid != os.geteuid():
        raise PermissionError(errno.EACCES, f"{path} is not a {kind} of this account")
    return status.st_mode & 0o077


def _require_private(path: Path, status: os.stat_result, kind: str) -> None:
    """Raise ``PermissionError`` unless *path* is this account's alone: as :func:`_others_can`."""
    if _others_can(path, status, kind):
        mode = stat.S_IMODE(status.st_mode)
        raise PermissionError(errno.EACCES, f"{path} is open to other accounts (mode {mode:04o})")


def close_to_others(folder: Path, status: os.stat_result, rights: int) -> None:
    """Take the permission bits *rights* of *folder*, a folder of this account, from the others.

    The log says so when another account had one of them.

    Args:
        folder: A folder of this account.
        status: Its ``os.stat_result``: of the link, if it is one.
        rights: The permission bits no other account may have, as in a
            mode: ``0o022`` to change what is in the folder, ``0o077``
            for every right.

    Raises:
        PermissionError: *status*, of *folder*, is not that of a folder of this account.
    """
    if _others_can(folder, status, "folder") & rights:
        mode = stat.S_IMODE(status.st_mode)
        os.chmod(folder, mode & ~rights)
        logger.warning(
            "%s was open to other accounts (mode %04o): it is mode %04o now",
            folder,
            mode,
            mode & ~rights,
        )


def private_home(home: Path) -> None:
    """Make the machine home *home*, private, if it is missing; let no other account change it.

    Args:
        home: The machine home.

    Raises:
        PermissionError: It is not a folder of this account.
    """
    with suppress(FileExistsError):
        home.mkdir(mode=0o700, parents=True)
    close_to_others(home, os.stat(home), 0o022)


def _private_bytes(path: Path) -> bytes:
    """Return what the file *path* holds, if it is a file of this account's alone and no link.

    The open file is looked at as well as the name: what is read is what was checked.

    Raises:
        PermissionError: It is not such a file (:func:`_require_private`).
        OSError: It is missing or unreadable.
    """
    _require_private(path, os.lstat(path), "file")
    with open(path, "rb", opener=owner_only) as file:
        _require_private(path, os.fstat(file.fileno()), "file")
        return file.read()


_kept: dict[Path, tuple[_Stamps, MachineKeys]] = {}
"""The keys last read from each ``keys/`` folder, with the revision of the files they were."""


def _stamps(keys: Path) -> _Stamps | None:
    """Return the revision of the four key files of *keys*; ``None`` unless all are private files.

    From one ``lstat`` of each name, which reads no file.  A name that
    is missing, a link, another account's or open to other accounts
    has no revision: the reading that follows tells what is wrong with
    it (:func:`_private_bytes`).
    """
    stamps = []
    try:
        for name in _KEY_FILES:
            status = os.lstat(keys / name)
            _require_private(keys / name, status, "file")
            stamps.append((
                status.st_dev, status.st_ino, status.st_size,
                status.st_mtime_ns, status.st_ctime_ns,
            ))
    except OSError:
        return None
    return tuple(stamps)


def machine_keys(keys: Path, make: bool = True, wait: float | None = None) -> MachineKeys:
    """Return the machine's keys in the folder *keys*, which a machine without it gets here.

    The name of the folder is put on disk before its keys are used,
    whoever made them: a store sealed to keys that a power failure took
    away would never open again.

    The four files are read while *keys* names one folder.  The renewal
    of the keys (``src/kiss/scripts/renew_machine_keys.py``) moves the
    folder away and another into its place: a caller it overtakes reads
    again, so that nobody gets the sealing pair of the keys that were
    with the signing pair of the new ones, and one that makes keys
    waits for the new ones meanwhile (:func:`keys_lock`).  The keys
    returned are those of the moment: a caller that seals with them
    what must still open after a renewal puts it in place under that
    lock, and only while the folder still holds them
    (:func:`holding_keys`, :func:`holds_keys`).

    Reading the keys proves both pairs, which takes two milliseconds
    (a signature, mostly), and a daemon asks for them at every
    handshake of a machine link.  So the keys that were read are kept
    for as long as the four files are the ones they were read from:
    every call still looks at the machine home, the folder and the
    four names (whose they are, who else may reach them, that none is
    a link), and reads and proves the keys again when a file's
    device, inode, size or one of its two times has changed.  The
    keys of files that have changed are let go of at once, and keys
    read less than :data:`_SETTLED_NS` after their files changed are
    not kept.  The kept keys are those of one such reading, and the
    files of a folder moved into the place of theirs are other files:
    a renewal is a change like any other.

    Args:
        keys: ``keys/`` of a machine home.
        make: ``False`` for a caller that only opens what was sealed:
            nothing is made or changed for it, neither keys nor the
            machine home, and a machine without keys, or with none in
            place while they are renewed, is a ``FileNotFoundError``.
        wait: The most seconds to wait, while no keys are in place, for
            whoever makes them or renews them; ``None`` waits until
            they are, as a process does that cannot go on without them.

    Raises:
        TimeoutError: No keys were in place, and the lock of whoever
            makes or renews them was another's, for longer than *wait*.
        kiss.core.pqc.Unavailable: This machine cannot make such keys.
        kiss.core.pqc.Tampered: A public key is not the one of its private seed.
        PermissionError: The machine home is not a folder of this account,
            or the folder or a file of the keys is not this account's
            alone: another account's, a link, or open to other accounts.
        OSError: A file of the folder is missing or unreadable, or the
            folder cannot be put on disk.
    """
    if make:
        private_home(keys.parent)
    while True:
        if make:
            if not (keys / "machine.kem").exists():
                _make_machine_keys(keys, wait)
            sync_folder(keys.parent)
        try:
            folder = os.lstat(keys)
        except FileNotFoundError:
            if not make:
                raise
            continue  # moved away since the look above: the next round waits for the new keys
        _require_private(keys, folder, "folder")
        now = time.time_ns()
        stamps = _stamps(keys)
        kept = _kept.get(keys)
        if kept is not None and kept[0] == stamps:
            return kept[1]
        _kept.pop(keys, None)
        try:
            kem, kem_seed, sig, sig_seed = (_private_bytes(keys / name) for name in _KEY_FILES)
        except FileNotFoundError:
            if _in_place(keys, folder):
                raise
            continue
        if _in_place(keys, folder):
            break
    seal, sign = pqc.SealKey(kem, kem_seed), pqc.SignKey(sig, sig_seed)
    require_pair(seal, "keys/machine.kem.pub")
    try:
        pqc.sign(sign, b"", _PROBE)
    except ValueError as error:
        raise pqc.Tampered("keys/machine.sig.pub is not the public key of its seed") from error
    loaded = MachineKeys(seal, sign)
    if stamps is not None and max(max(stamp[3:]) for stamp in stamps) + _SETTLED_NS < now:
        _kept[keys] = stamps, loaded
    return loaded


def _in_place(keys: Path, folder: os.stat_result) -> bool:
    """Whether *keys* still names the folder that had the status *folder*: nothing moved it away."""
    try:
        return os.path.samestat(os.lstat(keys), folder)
    except FileNotFoundError:
        return False


def keys_lock(keys: Path) -> Path:
    """Return the lock file held by whoever makes the folder of machine keys *keys* or moves it.

    ``.keys.lock`` in the machine home for its ``keys/``: the renewal of
    the keys (``src/kiss/scripts/renew_machine_keys.py``) holds it from
    its first step to its last, so that a process that wants the keys
    while none are in place waits for the new ones instead of making a
    pair of its own, and one that has sealed with them waits before it
    puts that in place (:func:`holding_keys`).
    """
    return keys.parent / f".{keys.name}.lock"


@contextmanager
def holding_keys(keys: Path, timeout: float | None = None) -> Iterator[None]:
    """Hold the lock of the folder of machine keys *keys* for the block (:func:`keys_lock`).

    For whoever makes the folder or moves it, and for whoever puts in
    place what it sealed with the keys of the folder
    (:func:`kiss.core.key_store.write`): no renewal replaces the keys
    during the block, so what :func:`holds_keys` says at its start
    holds to its end.  A thread that holds the lock already goes on:
    the renewal seals the stores of guests while it holds it.

    Args:
        keys: ``keys/`` of a machine home.
        timeout: The most seconds to wait for whoever holds the lock;
            ``None`` waits until it is free, as a process does that
            cannot go on without the keys.

    Raises:
        TimeoutError: The lock was another's for longer than *timeout*.
    """
    lock = os.path.realpath(keys_lock(keys))
    held: set[str] = _HELD.__dict__.setdefault("locks", set())
    if lock in held:
        yield
        return
    with exclusive_file_lock(Path(lock), timeout=timeout):
        try:
            held.add(lock)
            yield
        finally:
            held.discard(lock)


def holds_keys(keys: Path, machine: MachineKeys) -> bool:
    """Return whether the folder *keys* holds the keys *machine*: no renewal has replaced them.

    Args:
        keys: ``keys/`` of a machine home.
        machine: Keys that :func:`machine_keys` returned for that folder.
    """
    try:
        found = [(keys / name).read_bytes() for name in ("machine.kem.pub", "machine.sig.pub")]
    except FileNotFoundError:
        return False
    return found == [machine.seal.public, machine.sign.public]


def _make_machine_keys(keys: Path, wait: float | None) -> None:
    """Make the folder *keys* with two new key pairs: whole, or not at all.

    The four files are written into a folder beside it, which then takes
    its name.  Makers take turns (:func:`holding_keys`), each waiting
    *wait* seconds at most for its own: of two at once (two daemons on
    one machine home) the second finds the first one's keys and leaves
    them.
    """
    from kiss.core.utils import rmtree_force

    with holding_keys(keys, wait):
        if (keys / "machine.kem").exists():
            return
        staged = Path(tempfile.mkdtemp(prefix="keys.new-", dir=keys.parent))
        try:
            seal, sign = pqc.new_seal_key(), pqc.new_sign_key()
            write_durably(staged / "machine.kem", [cast(bytes, seal.seed)])
            write_durably(staged / "machine.kem.pub", [seal.public])
            write_durably(staged / "machine.sig", [cast(bytes, sign.seed)])
            write_durably(staged / "machine.sig.pub", [sign.public])
            os.rename(staged, keys)
        finally:
            rmtree_force(staged)


@singularity.takes_over("multiuser.user_key")
def held_key(folder: Path) -> pqc.SealKey | None:
    """Return the key pair of the user folder *folder* when the machine does not hold its seed.

    A machine of one user holds the seed of every pair, in
    ``store.key``, and the answer is ``None``.  Where several users are
    served, a user may keep the seed under a key of their own; the
    module that knows answers there, with the pair that user unlocked.

    Args:
        folder: ``users/<slug>`` of the machine home.

    Raises:
        OSError: The user holds the seed and has not unlocked the store.
    """
    return None


def user_key(folder: Path, machine: MachineKeys, make: bool = True) -> pqc.SealKey:
    """Return the key pair of the user folder *folder*, which a user without one gets here.

    ``store.pub`` and the seed in ``store.key``.  A folder that has
    neither a key nor a sealed store (``store.kpq``) is a new user's, or
    one whose first opening was cut short before the keys were made: it
    gets a new pair.  A folder with a sealed store and no key gets
    none: a new pair would not open that store.  A pair whose seed its
    user holds (:func:`held_key`) is that user's to give, and nothing
    is read or made here.

    Args:
        folder: ``users/<slug>`` of the machine home.
        machine: The keys of that machine.
        make: ``False`` for a caller that only opens what was sealed:
            no pair is made for it, and a folder without one is a
            ``FileNotFoundError``.

    Raises:
        kiss.core.pqc.Tampered: ``store.key`` is not what this machine
            sealed for this user, or ``store.pub`` is not the public key
            of the seed in it.
        OSError: A file of the pair is missing or unreadable, a new
            pair cannot be written, or the user who holds the seed has
            not unlocked the store.
    """
    held = held_key(folder)
    if held is not None:
        return held
    context = b"kiss-store-key|" + folder.name.encode()
    if make and not any((folder / made).exists() for made in ("store.kpq", "store.key")):
        new = pqc.new_seal_key()
        write_durably(folder / "store.pub", [new.public])
        sealed = pqc.seal(machine.seal.public, cast(bytes, new.seed), context)
        write_durably(folder / "store.key", [sealed])
    seed = pqc.unseal(machine.seal, (folder / "store.key").read_bytes(), context)
    key = pqc.SealKey((folder / "store.pub").read_bytes(), seed)
    return require_pair(key, f"store.pub of {folder.name}")


def require_pair(key: pqc.SealKey, public_file: str) -> pqc.SealKey:
    """Return *key* if its public half is its seed's; else ``Tampered``, naming *public_file*.

    Args:
        key: A key pair for sealing, with its seed.
        public_file: What the error calls the public half: the file it is in.

    Raises:
        kiss.core.pqc.Tampered: The public half of *key* is not the one of its seed.
    """
    try:
        pqc.unseal(key, pqc.seal(key.public, b"", _PROBE), _PROBE)
    except ValueError as error:
        raise pqc.Tampered(f"{public_file} is not the public key of its seed") from error
    return key


def write_durably(path: Path, parts: Iterable[bytes]) -> None:
    """Replace the file *path* by one holding *parts*: whole and on disk, or the old one stays.

    :func:`stage_durably`, then :func:`replace_durably`.

    Args:
        path: The file to replace, or to make: its owner's alone.
        parts: What the file is to hold, in their order.

    Raises:
        OSError: The file cannot be written or put on disk.
    """
    replace_durably(stage_durably(path, parts), path)


def stage_durably(path: Path, parts: Iterable[bytes]) -> Path:
    """Return a file beside *path* that holds *parts*, whole and on disk, to take its place.

    For a caller that has more to do before *path* may change;
    :func:`replace_durably` puts the file in its place.  The parts are
    written as they come, into a file that is made for them: what lies
    under its name, of an earlier try or of somebody else, a file or a
    link, is deleted and never written to.  If one of the parts cannot
    be had or written, the file is deleted at once.

    One writer of *path* at a time, which is the caller's to see to (a
    lock of the store, of the user or of the home that *path* is in):
    the name of the file is the same for all, so that a writer that was
    cut short leaves one file, which the next deletes.  A second writer
    meanwhile would delete what the first has written here.

    Args:
        path: The file to replace, or to make.
        parts: What the file is to hold, in their order.

    Returns:
        The file, its owner's alone: ``<path>.new``.

    Raises:
        OSError: The file cannot be written or put on disk.
    """
    staged = path.with_name(path.name + ".new")
    staged.unlink(missing_ok=True)
    try:
        with open(staged, "xb", opener=owner_only) as file:
            for part in parts:
                file.write(part)
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged


def replace_durably(staged: Path, path: Path) -> None:
    """Put the file *staged*, which :func:`stage_durably` made for it, in the place of *path*.

    A file that cannot take the place is deleted, and *path* stays as it was.
    So it is where the folder cannot be opened to put its names on disk
    (its owner may write it and not read it): the folder is opened
    before the file takes the place, not after.

    Args:
        staged: The file to put in place.
        path: The file to replace, or to make.

    Raises:
        OSError: The file cannot be put in place, or its folder not on disk.
    """
    try:
        if os.name == "nt":  # pragma: no cover - Windows cannot open a folder: sync_folder
            os.replace(staged, path)
            return
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.replace(staged, path)
            os.fsync(folder)
        finally:
            os.close(folder)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def owner_only(path: str, flags: int) -> int:
    """Open *path* for ``open()``, never through a link; a file it makes is its owner's alone.

    Args:
        path: The file ``open()`` was called with.
        flags: The flags ``open()`` made of its mode.

    Returns:
        The descriptor of the open file.

    Raises:
        OSError: The file cannot be opened: also when *path* is a
            symbolic link, on a system that has ``os.O_NOFOLLOW``.
    """
    return os.open(path, flags | _NO_LINK, 0o600)


def sync_folder(folder: Path) -> None:
    """Put the names in *folder* on disk.  Windows cannot open a folder, and keeps them itself.

    Args:
        folder: The folder in which a name was made, changed or deleted.

    Raises:
        OSError: The folder cannot be opened or put on disk.
    """
    if os.name == "nt":
        return
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
