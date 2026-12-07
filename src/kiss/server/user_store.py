# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Sealed per-user stores: each guest's private KISS home, encrypted while nobody uses it.

A machine has one owner and the guests the owner lets in.  The owner's
KISS home is the machine home, as it always was.  Each guest gets a KISS
home of their own, their **store**: API keys, connector sign-ins, MCP
tokens, memory, the browser profile, everything code keeps under
:func:`kiss.core.config.kiss_home`, which is the store wherever code runs
in that guest's context (:mod:`kiss.core.user_context`).  A store is a
plain folder only while its user is active.  The rest of the time it is
one sealed file that opens only with a key of this machine, so a copy of
it (a backup, a synced folder, a stolen disk without the machine's keys)
tells nothing.  Whoever has the OS account of the daemon has those keys:
sealing does not protect against them.

Everything is under the machine home, folders ``0700`` and files ``0600``::

    keys/machine.kem         the machine's private seed for unsealing
    keys/machine.kem.pub     its public key
    keys/machine.sig         the machine's private seed for signing
    keys/machine.sig.pub     its public key
    users/<slug>/store.pub   the user's public key: what a store is sealed to
    users/<slug>/store.key   the user's private seed, sealed to the machine's key
    users/<slug>/store.kpq   the sealed store
    users/<slug>/store/      the store while it is open; absent while it is sealed
    users/<slug>/store.open  an empty file that says store/ was opened by this module
    users/<slug>/home/       HOME of the programs run for the user; never sealed
    users/<slug>/home/work/  the user's default work folder
    users/<slug>.lock        locked by the daemon that has the store open; gone once it is sealed

All of it is the daemon's account's alone.  A machine home that this
module makes is ``0700``.  One that is there must be a folder of this
account: other accounts lose the right to change what is in it, and
every right to ``users/``, for whoever can add or rename a name there
can put a folder of their own in the place of the keys or of the
stores.  ``keys/`` and its four files must be this account's with no
right for anybody else, and none of them a link: keys that another
account could have read or planted are not loaded, and the machine
keeps no stores (:meth:`UserStores.available` says why).

``store.kpq`` is the tar archive of the store as a sealed stream
(``pqc.seal_stream`` to the user's public key under the context
``kiss-store|<slug>``), then the machine's signature under
``kiss-store-sig|<slug>``, then the length of the signature as four
bytes.  What is signed is the digest of the sealed stream followed by
the stream's length as eight bytes; the digest is taken while the stream
is written.  Opening reads the file twice.  The first time it takes the
digest and checks the signature, so a file that this machine did not
make for this user is refused before anything of it is used; then the
user's seed is unsealed from ``store.key`` (context
``kiss-store-key|<slug>``) and checked against ``store.pub``, and the
second time the stream is opened and unpacked as it is read.  The first
reading makes, for every piece, a proof of what it read there (with a
key of this one opening and of that place), and a piece of the second
reading is opened only if it fits the proof of its place: what somebody
wrote into the file between the two, or moved in it, is refused, not
opened.  The proofs are not kept in memory, where a large store would
have many: they are written to a temporary file in the user's folder,
which has no name where the operating system can make a file without
one, and is gone when the opening ends.  The slug in every context
makes one user's files useless in another user's folder.
:mod:`kiss.core.pqc` does all the cryptography and names every
algorithm.  ``keys/`` is made with its four files at once by whoever
needs it first, so daemons that start together on one machine home end
up with one set of keys.

A sealed store keeps every folder, every file with its content,
permission bits and modification time, and every link that leads to
something in the store, or to nothing, as a link.  It does not keep a
link that leads out of the store (its target is an absolute path, or
the way to it leaves the store at any step: a name looked up through it
would be outside the store), the set-id and sticky bits, the caches
of a browser profile (the folders of ``browser_profile*/`` that the
browser fills again; cookies, sign-ins, site data and settings are
kept), sockets and pipes, who owns a file, or that two names were one
file.  What it does not keep is not made when a store is opened either,
whatever the archive holds.  A store of any size is sealed and opened as
a stream: sealing takes about four megabytes of memory and opening about
ten, however much its files hold.  Opening also keeps the name of every
folder and of every link of the store until it is done, a kilobyte or so
for each: a folder gets its permission bits when it has been filled,
and a link is judged when all that it may lead through is there.  A
file that gets shorter while it is read is not sealed with content made
up for the rest: sealing fails, the store stays open and is tried again.

Whoever works for a guest **holds** the store (:meth:`UserStores.acquire`,
:meth:`UserStores.release`, or both with the guest context in
:meth:`UserStores.use`): each connection of the guest, each running task,
each command being handled.  A store that nobody has held for
:data:`IDLE_SECONDS` is sealed by a background thread
(:meth:`UserStores.start`), and the folder is removed.  A store that
cannot be sealed stays open, as plain files, and
:meth:`UserStores.unsealed` says so.

A ``use`` block does not leave its hold behind, whatever ends it.  The
daemon stops a task by raising an exception in its thread, between any
two steps of it.  The block lets go in one step, which such an exception
cannot split.  A stop that comes just as the block is entered or left,
before that step, makes the block let go a little later: when the
exception has been dealt with and dropped, and at the latest when the
thread ends, for a block holds no longer than its thread lives.  A
thread that can be stopped that way holds through ``use``; an ``acquire``
whose ``release`` such an exception skips stays counted until the daemon
ends.

Daemons that share a machine home (a new one that starts while the old
one shuts down, a second one beside the first) share its stores, one
daemon at a time for each store.  The daemon that opens a store owns it,
by a lock on ``users/<slug>.lock``, until it has sealed it.  The others
leave that store alone: their sealer and their ``recover`` skip it, and
their ``acquire`` waits a few seconds for the owner to seal it, then
gives up.  The lock ends with its process, so a store that a dead daemon
left open is nobody's and is sealed by the next daemon that looks.

A crash or a power failure at any point loses no sealed data and leaves
no half-made store behind:

* a folder is put on disk, its name in the folder it is in, when it is
  made, and the machine's keys before they are used;
* the archive is written beside ``store.kpq``, into a file that is made
  for it (whatever lies under that name is deleted, never written to),
  put on disk, and only then takes its name;
* an archive is unpacked into ``store.new/`` and put on disk before that
  folder is renamed to ``store/`` and ``store.open`` is made;
* a new user's keys are made once the empty ``store/`` and ``store.open``
  are there, and a store whose keys were never made gets them when it is
  sealed;
* after sealing, ``store.open`` is removed and ``store/`` renamed to
  ``store.old/`` before it is deleted.

So a ``store/`` with ``store.open`` is always a whole store, and the
newest: one that a crashed daemon left is sealed when the next one starts
(:meth:`UserStores.recover`).  And keys without an archive and without
an open store are what is left when the archive was lost: such a store
is refused, never started anew with new keys, which could not open the
archive if it is found again.  A ``store/`` without ``store.open`` is
not a store: it was made by code that wrote under the store's path
without holding it, after the store was sealed.  It is deleted, never
sealed over the archive.  ``store.new/``, ``store.old/``,
``store.kpq.new`` and a ``store.proofs-*`` file are leftovers of an
interrupted open or seal and deleted as well.
"""

from __future__ import annotations

import errno
import io
import logging
import math
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Buffer, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath
from typing import IO, BinaryIO, cast

from kiss.core import pqc, user_context
from kiss.core.config import machine_home
from kiss.core.file_lock import lock_exclusive
from kiss.core.locked import locked_call
from kiss.core.user_context import UserContext
from kiss.core.utils import rmtree_force

logger = logging.getLogger(__name__)

IDLE_SECONDS = 60.0
"""How long a store that nobody holds stays open before it is sealed."""

_TICK_SECONDS = 5.0
"""How often the background thread looks for idle stores."""

_SLUG_ADDRESS_CHARS = 100
"""How much of an address a slug spells out; the digest after it tells users apart."""

_BROWSER_CACHES = frozenset(
    {
        "Cache",
        "Code Cache",
        "Media Cache",
        "GPUCache",
        "GPUPersistentCache",
        "ShaderCache",
        "GrShaderCache",
        "GraphiteDawnCache",
        "DawnGraphiteCache",
        "DawnWebGPUCache",
        "Shared Dictionary",
        "CertificateRevocation",
        "component_crx_cache",
        "extensions_crx_cache",
        "Crashpad",
    }
)
"""Folders of a browser profile a sealed store leaves out: the browser makes them again.

The names are Chromium's own: its caches of responses, of compiled scripts
and of media, of compiled shaders and GPU pipelines, the compression
dictionaries and the certificate revocation list it downloaded, the
installers its updater keeps, and its crash reports.
"""

_SYNC_BATCH = 32
"""How many unpacked files are put on disk together; so many are open at once."""

_PIECE_BYTES = 2**20
"""How much of a file or of an archive is read at a time."""

_MOST_SIGNATURE_BYTES = 2**16
"""More than any signature takes: the most that is read of a ``store.kpq`` as its signature."""

_PROOFS = "store.proofs-"
"""How the name of the file of an opening's proofs starts, where that file has a name."""

_PROOF_BYTES = len(pqc.encrypt(bytes(32), b"", b""))
"""How long one proof is: nothing, encrypted (:func:`_as_first_read`)."""

_PROBE = b"kiss-key-pair"
"""The context of the empty message that shows whether two halves of a key belong together."""

_NO_LINK = getattr(os, "O_NOFOLLOW", 0)
"""The flag that makes ``os.open`` fail on a symbolic link instead of opening what it names."""

_MOST_LINKS = 40
"""How many links an operating system follows on the way to one file, at most (Linux)."""


def slug(email: str) -> str:
    """Return the name of the folder of the user *email* under ``users/``.

    It is the address in lower case with every character outside
    ``[a-z0-9._-]`` replaced by ``_`` (its first 100 characters), a ``-``
    and the first 16 hexadecimal characters of the address's digest:
    readable, different for every address, and a safe file name anywhere.

    Args:
        email: The user's e-mail address, in any case.

    Raises:
        ValueError: *email* is empty.  Only guests have a store: the owner's
            is the machine home.
    """
    email = email.strip().lower()
    if not email:
        raise ValueError("only a user with an e-mail address has a store")
    readable = re.sub(r"[^a-z0-9._-]", "_", email)[:_SLUG_ADDRESS_CHARS]
    return f"{readable}-{pqc.digest(email.encode())[:16]}"


@dataclass(frozen=True)
class _MachineKeys:
    """The machine's two key pairs, ``keys/machine.kem`` and ``keys/machine.sig``."""

    seal: pqc.SealKey
    sign: pqc.SignKey


@dataclass
class _Slot:
    """Who holds one user's store, and the lock everything done to that store takes.

    Attributes:
        lock: Held while the store is opened, sealed, counted or deleted.
        owned: The locked ``users/<slug>.lock`` while this process is the
            one that works on the user's folder: from before it opens
            the store until it has sealed it.
        user: The user's address, once the store was asked for by it;
            ``''`` for a folder this process only found on disk.
        holders: How many acquires have not been released yet.
        blocks: The ``use`` blocks that hold the store, each with the
            thread that entered it.  A block takes itself out without
            the lock, so the sealer goes through a copy.
        idle_since: ``time.monotonic()`` of the last release, or of the
            last try to seal the store that failed; forever ago for a
            store this process never held.
        problem: Why the store could not be sealed the last time, so the
            log says it once and not at every try; ``''`` once it is
            sealed, or opened again.
    """

    lock: threading.RLock = field(default_factory=threading.RLock)
    owned: BinaryIO | None = None
    user: str = ""
    holders: int = 0
    blocks: dict[object, threading.Thread] = field(default_factory=dict)
    idle_since: float = -math.inf
    problem: str = ""


class UserStores:
    """The stores of the guests of one machine; a daemon has one (:func:`default`).

    Every method may be called from any thread.  Each user has a lock of
    their own and no method takes two, so opening or sealing one user's
    store, however large, never makes another user wait.
    """

    def __init__(self, root: Path | None = None, wait: float = 10.0) -> None:
        """Set up the stores under *root*; nothing is read or written yet.

        Args:
            root: The machine home; ``None`` for the one of this process
                (:func:`kiss.core.config.machine_home`).
            wait: How many seconds :meth:`acquire` and :meth:`forget` wait
                for another daemon on the same machine home to seal a
                store it has open.
        """
        self._root = machine_home() if root is None else root
        self._wait = wait
        self._slots: dict[str, _Slot] = {}
        self._unlisted = ""
        self._machine: _MachineKeys | None = None
        self._sealer: threading.Thread | None = None
        self._stopped = threading.Event()

    def available(self) -> str:
        """Return ``''`` when this machine can seal stores, else why it cannot.

        It cannot when the installed ``cryptography`` lacks the post-quantum
        algorithms (:class:`kiss.core.pqc.Unavailable`), or when the
        machine's keys are damaged, unreadable or not this account's alone
        (the folder or a file of them is open to other accounts, a link,
        or in a machine home that is another account's).  Guests are then
        refused with the returned text: nothing of theirs is ever kept
        unsealed instead.  A machine that has no keys yet gets them here.
        """
        try:
            self._keys()
        except (pqc.Unavailable, pqc.Tampered) as error:
            return str(error)
        except OSError as error:
            return f"the keys of this machine cannot be read: {error.strerror}"
        return ""

    def context(self, user: str) -> UserContext:
        """Return the guest context of *user*: the address and where the store and the home are.

        Nothing is opened or made: the store is there only while somebody
        holds it (:meth:`acquire`, :meth:`use`).

        Args:
            user: The guest's e-mail address.

        Raises:
            ValueError: *user* is empty.
        """
        folder = self._root / "users" / slug(user)
        return UserContext(user.strip().lower(), folder / "store", folder / "home")

    def acquire(self, user: str) -> Path:
        """Hold the store of *user*, opening it first if it is sealed, and return its folder.

        A new user gets keys, an empty store and a home with ``work/``.
        The store stays open until every acquire was matched by a
        :meth:`release` and :data:`IDLE_SECONDS` went by.  Opening takes
        about a fifth of a second for 50 MB and three to four seconds
        for a gigabyte, so not on an event loop.

        Args:
            user: The guest's e-mail address.

        Returns:
            The folder of the open store, the guest's KISS home.

        Raises:
            ValueError: *user* is empty.
            kiss.core.pqc.Unavailable: This machine cannot seal stores
                (:meth:`available`), so it keeps none.
            kiss.core.pqc.Tampered: The sealed store, the user's keys or
                the machine's keys are not what this machine wrote, or
                the sealed store is gone and its keys are not.  The
                store stays sealed.
            TimeoutError: Another daemon on this machine home has the
                store open and did not seal it in time.
            OSError: A file could not be read or written, or put on
                disk; a ``PermissionError`` when the machine's keys, the
                machine home or ``users/`` are not this account's alone.
        """
        name, slot = self._slot_of(user)
        return locked_call(slot.lock, self._hold, name)

    def release(self, user: str) -> None:
        """Give back one :meth:`acquire` of the store of *user*.

        Args:
            user: The guest's e-mail address.

        Raises:
            ValueError: *user* is empty.
            RuntimeError: Nobody holds the store.
        """
        name, slot = self._slot_of(user)
        locked_call(slot.lock, self._let_go, name)

    @contextmanager
    def use(self, user: str) -> Iterator[UserContext]:
        """Hold the store of *user* and run the block in that user's context.

        Inside the block :func:`kiss.core.config.kiss_home` is the user's
        store.  A thread the block starts sees that only when it is
        started through :func:`kiss.core.user_context.run_in`, and it has
        to hold the store itself if it can outlive the block.

        The block holds the store until it is left, however it is left:
        by an exception that another thread raised in this one as well,
        which is how the daemon stops a task.  It belongs to the thread
        that entered it and holds no longer than that thread lives.

        Args:
            user: The guest's e-mail address.

        Yields:
            The guest context of *user*.

        Raises:
            ValueError, kiss.core.pqc.Unavailable, kiss.core.pqc.Tampered,
            TimeoutError, OSError: As :meth:`acquire`; the block does not run.
        """
        name, slot = self._slot_of(user)
        block = object()
        try:
            locked_call(slot.lock, self._enter, name, block)
            ctx = self.context(user)
            with user_context.use(ctx):
                yield ctx
        finally:
            # First of all, and one call: an exception raised in this thread from outside
            # arrives between two calls, so it cannot keep the block among the holders.
            slot.blocks.pop(block, None)
            slot.idle_since = time.monotonic()

    def seal_idle(self, now: float | None = None) -> None:
        """Seal every open store that nobody has held for :data:`IDLE_SECONDS`.

        What the background thread does every few seconds.  A store that
        cannot be sealed stays open, the log says why, the others are
        sealed all the same, and it is tried again an idle time later.
        A store that another daemon has open is that daemon's to seal.
        When ``users/`` is there and cannot be listed, no store is
        sealed: the log and :meth:`unsealed` say so, and the next look
        tries again.

        Args:
            now: The ``time.monotonic()`` to judge by; ``None`` for the
                present.  A later one seals stores without waiting.
        """
        self._seal_stores((time.monotonic() if now is None else now) - IDLE_SECONDS)

    def seal_all(self) -> None:
        """Seal every open store, held or not: for the shutdown of the daemon.

        What a holder writes into its store afterwards is lost.  A store
        that another daemon has open is that daemon's to seal.
        """
        self._seal_stores(None)

    def recover(self) -> None:
        """Seal every open store that nobody holds: for the start of the daemon.

        A daemon that crashed or was killed left its users' stores open.
        They hold the newest content, so each is sealed over its archive.
        What a daemon that still runs has open is left alone.  A
        ``users/`` that cannot be listed is told as :meth:`seal_idle`
        tells it, never raised: the daemon starts all the same.
        """
        self._seal_stores(math.inf)

    def start(self) -> None:
        """Start the thread that seals idle stores, until :meth:`stop`.

        Its first look is at once, so it also seals what :meth:`recover`
        would.
        """
        if self._sealer is None:
            self._stopped.clear()
            self._sealer = threading.Thread(
                target=self._seal_idle_until_stopped, name="user-stores", daemon=True
            )
            self._sealer.start()

    def stop(self) -> None:
        """End the thread of :meth:`start` and wait for it; :meth:`seal_all` seals the stores."""
        if self._sealer is not None:
            self._stopped.set()
            self._sealer.join()
            self._sealer = None

    def forget(self, user: str) -> None:
        """Delete everything of *user* for good: the store, sealed or open, its keys and the home.

        Args:
            user: The guest's e-mail address.

        Raises:
            ValueError: *user* is empty.
            TimeoutError: Another daemon on this machine home has the
                store open and did not seal it in time.  Nothing is deleted.
            PermissionError: The machine home or ``users/`` is not a
                folder of this account.  Nothing is deleted.
        """
        name, slot = self._slot_of(user)
        locked_call(slot.lock, self._delete, name)

    def unsealed(self) -> dict[str, str]:
        """Return the users whose store could not be sealed, each with why it could not.

        Such a store lies open on disk, as plain files, though nobody may
        be using it: a file of it cannot be read or changed while it was
        read, the disk is full, the user's key is damaged.  The sealer
        tries again every :data:`IDLE_SECONDS`, and a user is listed until
        the store is sealed or forgotten.

        Returns:
            The text of the error of the last try, by the user's e-mail
            address.  A store that a daemon before this one left open
            is listed by the name of its folder under ``users/``
            (:func:`slug`) until its user asks for it: a folder does not
            say whose it is.  Under ``users/`` is why that folder could
            not be listed at the last look for stores to seal: any
            store may then lie open, and none was sealed.
        """
        unsealed = {
            slot.user or name: slot.problem
            for name, slot in list(self._slots.items())
            if slot.problem and _has_work(self._root / "users" / name)
        }
        return {"users/": self._unlisted, **unsealed} if self._unlisted else unsealed

    def _slot(self, name: str) -> _Slot:
        """Return the slot of the user folder *name*; the same one to every caller."""
        return self._slots.get(name) or self._slots.setdefault(name, _Slot())

    def _slot_of(self, user: str) -> tuple[str, _Slot]:
        """Return the name of the folder of *user* and its slot, which learns the address."""
        name = slug(user)
        slot = self._slot(name)
        slot.user = user.strip().lower()
        return name, slot

    def _keys(self) -> _MachineKeys:
        """Return the machine's keys, read on first use (and made on a machine without)."""
        if self._machine is None:
            self._machine = _machine_keys(self._root / "keys")
        return self._machine

    def _hold(self, name: str) -> Path:
        """Count one more holder of the store in the user folder *name*; open it if sealed."""
        store = self._opened(name)
        self._slots[name].holders += 1
        return store

    def _enter(self, name: str, block: object) -> None:
        """Make *block* a holder of the store in the user folder *name*; open it if sealed."""
        self._opened(name)
        self._slots[name].blocks[block] = threading.current_thread()

    def _opened(self, name: str) -> Path:
        """Return ``store/`` of the user folder *name*, which is opened first if it is sealed.

        This process owns the folder from here on.  If the store cannot be
        opened it lets go of the folder again, unless it owned it before
        this call: then a store is open there, and others may hold it.
        """
        self._keys()  # A machine whose keys are damaged makes nothing, not even a lock file.
        folder, slot = self._root / "users" / name, self._slots[name]
        owned = slot.owned is not None
        self._must_own(name)
        try:
            if not _is_open(folder):
                self._open(folder)
                slot.problem = ""
        except BaseException:
            if not owned:
                self._disown(name)
            raise
        return folder / "store"

    def _delete(self, name: str) -> None:
        """Delete the user folder *name*, as the process that owns it."""
        self._must_own(name)
        try:
            rmtree_force(self._root / "users" / name)
        finally:
            self._disown(name)

    def _must_own(self, name: str) -> None:
        """Own the user folder *name*; ``TimeoutError`` if another daemon does not let go of it."""
        if not self._own(name, self._wait):
            raise TimeoutError(f"the store of {name} is open in another daemon on this machine")

    def _own(self, name: str, wait: float) -> bool:
        """Make this process the one that works on the user folder *name*; say whether it is.

        It is while it holds the lock on ``users/<name>.lock``, until
        :meth:`_disown`, which deletes that file.  So the file this call
        waited for may have lost its name meanwhile: only a lock on the
        file that still has the name counts.

        Args:
            name: The user folder.
            wait: How many seconds to wait for another process to let go.
        """
        slot, path = self._slots[name], self._root / "users" / f"{name}.lock"
        deadline = time.monotonic() + wait
        while slot.owned is None:
            _private_users(self._root)
            file = open(path, "a+b", opener=_owner_only)
            try:
                lock_exclusive(file, timeout=max(deadline - time.monotonic(), 0))
                if _names(path, file):
                    slot.owned = file
            except TimeoutError:
                return False
            finally:
                if slot.owned is None:
                    file.close()
        return True

    def _disown(self, name: str) -> None:
        """Let go of the user folder *name*, which this process owns, and delete its lock file."""
        slot = self._slots[name]
        file, slot.owned = cast(BinaryIO, slot.owned), None
        with suppress(OSError):  # Windows cannot delete an open file: there the lock file stays.
            os.unlink(file.name)
        file.close()

    def _let_go(self, name: str) -> None:
        """Count one holder less of the store in the user folder *name*."""
        slot = self._slots[name]
        if not slot.holders:
            raise RuntimeError(f"the store of {name} is released but not held")
        slot.holders -= 1
        slot.idle_since = time.monotonic()

    def _open(self, folder: Path) -> None:
        """Make ``store/`` in the user folder *folder*: its archive unpacked, or new and empty.

        A new user's keys are made last, when the empty store is open:
        a daemon that dies before has left an open store, which gets
        its keys when it is sealed, and never keys without a store.

        Raises:
            kiss.core.pqc.Tampered: The archive is not what this machine
                sealed for this user, or it is gone and a key is not.
        """
        machine = self._keys()
        for made in (folder, folder / "home", folder / "home" / "work"):
            made.mkdir(mode=0o700, exist_ok=True)
        _sync_folder(folder.parent)
        _sweep(folder)
        staged = folder / "store.new"
        new = not (folder / "store.kpq").exists()
        if not new:
            try:
                _unseal(folder, machine, staged)
            except BaseException:
                rmtree_force(staged)
                raise
        elif any((folder / key).exists() for key in ("store.pub", "store.key")):
            raise pqc.Tampered(
                f"the sealed store of {folder.name} is gone, its keys are not: "
                "put store.kpq back, or forget the user"
            )
        else:
            staged.mkdir(mode=0o700)
        os.rename(staged, folder / "store")
        (folder / "store.open").touch(mode=0o600)
        if new:
            _make_user_key(folder, machine)
        _sync_folder(folder)

    def _seal(self, folder: Path) -> None:
        """Replace ``store.kpq`` in *folder* by the sealed ``store/`` and remove that folder."""
        machine = self._keys()
        name = folder.name.encode()
        if not any((folder / made).exists() for made in ("store.kpq", "store.key")):
            _make_user_key(folder, machine)  # Its first open was cut short before it had them.
        public = _user_key(folder, machine).public
        sealed = pqc.seal_stream(public, _tar(folder / "store"), b"kiss-store|" + name)
        _write_durably(
            folder / "store.kpq", _signed(sealed, machine.sign, b"kiss-store-sig|" + name)
        )
        (folder / "store.open").unlink()
        os.rename(folder / "store", folder / "store.old")
        _sync_folder(folder)
        rmtree_force(folder / "store.old")

    def _seal_stores(self, idle_since: float | None) -> None:
        """Seal the open stores nobody has held since *idle_since*; every open one for ``None``.

        When the folder of the stores cannot be listed, none is sealed:
        the log says so once, :meth:`unsealed` until a later call lists it.
        """
        users = self._root / "users"
        try:
            folders, unlisted = _user_folders(users), ""
        except OSError as error:
            folders, unlisted = [], f"the folder cannot be listed: {error.strerror}"
            if unlisted != self._unlisted:
                logger.warning("No store in %s could be sealed: %s", users, unlisted)
        self._unlisted = unlisted
        for folder in folders:
            slot = self._slot(folder.name)
            try:
                locked_call(slot.lock, self._seal_if_idle, folder, slot, idle_since)
            except Exception as error:
                if str(error) != slot.problem:
                    logger.warning("The store in %s could not be sealed: %s", folder, error)
                slot.problem = str(error)
                slot.idle_since = time.monotonic()

    def _seal_if_idle(self, folder: Path, slot: _Slot, idle_since: float | None) -> None:
        """Seal the store in *folder* and clear leftovers there, if it is idle enough.

        Only as the process that owns the folder, and only then does it
        let go of it: with the store sealed.  A lock that a stopped task
        left behind on a sealed store is given back here as well.
        """
        idle = idle_since is None or (not _held(slot) and slot.idle_since <= idle_since)
        owned = slot.owned is not None
        if idle and (owned or _has_work(folder)) and self._own(folder.name, 0):
            _sweep(folder)
            if _is_open(folder):
                self._seal(folder)
            slot.problem = ""
            self._disown(folder.name)

    def _seal_idle_until_stopped(self) -> None:
        """Seal idle stores now and every few seconds, until :meth:`stop`."""
        self.seal_idle()
        while not self._stopped.wait(_TICK_SECONDS):
            self.seal_idle()


_defaults: dict[Path, UserStores] = {}
"""The stores :func:`default` made, by machine home (a daemon has one home, a test run many)."""


def default() -> UserStores:
    """Return the stores of this process's machine home, the one instance all callers share."""
    home = machine_home()
    return _defaults.get(home) or _defaults.setdefault(home, UserStores(home))


def _user_folders(users: Path) -> list[Path]:
    """Return every user's folder under *users*; none on a machine that never had a guest.

    Raises:
        OSError: *users* is there and cannot be listed, or what is in it
            cannot be looked at: not the same as no user.
    """
    folders = []
    try:
        with os.scandir(users) as entries:
            for entry in entries:
                with suppress(FileNotFoundError):  # A lock file, deleted since it was listed.
                    if stat.S_ISDIR(entry.stat(follow_symlinks=False).st_mode):
                        folders.append(Path(entry.path))
    except FileNotFoundError:
        return []
    return folders


def _is_open(folder: Path) -> bool:
    """Return whether the store in the user folder *folder* is open."""
    return (folder / "store.open").exists() and (folder / "store").is_dir(follow_symlinks=False)


def _has_work(folder: Path) -> bool:
    """Return whether the user folder *folder* holds something to seal or to delete."""
    names = ("store", "store.new", "store.old", "store.kpq.new")
    listed = any(os.path.lexists(folder / name) for name in names)
    return listed or any(folder.glob(_PROOFS + "*"))


def _held(slot: _Slot) -> bool:
    """Return whether somebody holds the store of *slot*.

    A ``use`` block whose thread has ended does not, and is forgotten
    here: that thread was stopped as it entered the block and never got
    to leave it.
    """
    alive = threading.enumerate()
    for block, thread in list(slot.blocks.items()):
        if thread not in alive:
            slot.blocks.pop(block, None)
    return bool(slot.holders or slot.blocks)


def _names(path: Path, file: BinaryIO) -> bool:
    """Return whether *path* is still the name of the open *file*, not of a newer file."""
    try:
        return os.path.samestat(path.stat(), os.fstat(file.fileno()))
    except FileNotFoundError:
        return False


def _sweep(folder: Path) -> None:
    """Delete what is not a store in *folder*: see the last paragraph of the module's text."""
    if not (folder / "store.open").exists():
        rmtree_force(folder / "store")
    rmtree_force(folder / "store.new")
    rmtree_force(folder / "store.old")
    (folder / "store.kpq.new").unlink(missing_ok=True)
    for proofs in folder.glob(_PROOFS + "*"):
        proofs.unlink(missing_ok=True)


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


def _close_to_others(folder: Path, status: os.stat_result, rights: int) -> None:
    """Take the permission bits *rights* of *folder*, a folder of this account, from the others.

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


def _private_home(home: Path) -> None:
    """Make the machine home *home*, private, if it is missing; let no other account change it.

    Raises:
        PermissionError: It is not a folder of this account.
    """
    with suppress(FileExistsError):
        home.mkdir(mode=0o700, parents=True)
    _close_to_others(home, os.stat(home), 0o022)


def _private_users(home: Path) -> None:
    """Make ``users/`` in the machine home *home*, if it is missing, for this account alone.

    Its name is put on disk, and other accounts are left no right to it.

    Raises:
        PermissionError: *home* or ``users/`` is not a folder of this account.
    """
    _private_home(home)
    users = home / "users"
    with suppress(FileExistsError):
        users.mkdir(mode=0o700)
    _close_to_others(users, os.lstat(users), 0o077)
    _sync_folder(home)


def _private_bytes(path: Path) -> bytes:
    """Return what the file *path* holds, if it is a file of this account's alone and no link.

    The open file is looked at as well as the name: what is read is what was checked.

    Raises:
        PermissionError: It is not such a file (:func:`_require_private`).
        OSError: It is missing or unreadable.
    """
    _require_private(path, os.lstat(path), "file")
    with open(path, "rb", opener=_owner_only) as file:
        _require_private(path, os.fstat(file.fileno()), "file")
        return file.read()


def _machine_keys(keys: Path) -> _MachineKeys:
    """Return the machine's keys in the folder *keys*, which a machine without it gets here.

    The name of the folder is put on disk before its keys are used,
    whoever made them: a store sealed to keys that a power failure took
    away would never open again.

    Raises:
        kiss.core.pqc.Unavailable: This machine cannot make such keys.
        kiss.core.pqc.Tampered: A public key is not the one of its private seed.
        PermissionError: The machine home is not a folder of this account,
            or the folder or a file of the keys is not this account's
            alone: another account's, a link, or open to other accounts.
        OSError: A file of the folder is missing or unreadable, or the
            folder cannot be put on disk.
    """
    _private_home(keys.parent)
    if not (keys / "machine.kem").exists():
        _make_machine_keys(keys)
    _sync_folder(keys.parent)
    _require_private(keys, os.lstat(keys), "folder")
    kem, kem_seed, sig, sig_seed = (
        _private_bytes(keys / name)
        for name in ("machine.kem.pub", "machine.kem", "machine.sig.pub", "machine.sig")
    )
    seal, sign = pqc.SealKey(kem, kem_seed), pqc.SignKey(sig, sig_seed)
    _require_pair(seal, "keys/machine.kem.pub")
    try:
        pqc.sign(sign, b"", _PROBE)
    except ValueError as error:
        raise pqc.Tampered("keys/machine.sig.pub is not the public key of its seed") from error
    return _MachineKeys(seal, sign)


def _make_machine_keys(keys: Path) -> None:
    """Make the folder *keys* with two new key pairs: whole, or not at all.

    The four files are written into a folder beside it, which then takes
    its name.  Nobody ever reads some of them, and of two makers at once
    (two daemons on one machine home) one wins: the other finds the
    winner's keys in the way of its own and leaves them.  Nothing else
    that goes wrong is taken for that.
    """
    staged = Path(tempfile.mkdtemp(prefix="keys.new-", dir=keys.parent))
    try:
        seal, sign = pqc.new_seal_key(), pqc.new_sign_key()
        _write_durably(staged / "machine.kem", [cast(bytes, seal.seed)])
        _write_durably(staged / "machine.kem.pub", [seal.public])
        _write_durably(staged / "machine.sig", [cast(bytes, sign.seed)])
        _write_durably(staged / "machine.sig.pub", [sign.public])
        try:
            os.rename(staged, keys)
        except OSError:
            if not (keys / "machine.kem").exists():
                raise
    finally:
        rmtree_force(staged)


def _make_user_key(folder: Path, machine: _MachineKeys) -> None:
    """Give the user folder *folder* a new key pair: ``store.pub`` and ``store.key``."""
    key = pqc.new_seal_key()
    context = b"kiss-store-key|" + folder.name.encode()
    _write_durably(folder / "store.pub", [key.public])
    _write_durably(
        folder / "store.key", [pqc.seal(machine.seal.public, cast(bytes, key.seed), context)]
    )


def _user_key(folder: Path, machine: _MachineKeys) -> pqc.SealKey:
    """Return the key pair of the user folder *folder*: ``store.pub`` and the seed in ``store.key``.

    Raises:
        kiss.core.pqc.Tampered: ``store.key`` is not what this machine
            sealed for this user, or ``store.pub`` is not the public key
            of the seed in it.
    """
    context = b"kiss-store-key|" + folder.name.encode()
    seed = pqc.unseal(machine.seal, (folder / "store.key").read_bytes(), context)
    key = pqc.SealKey((folder / "store.pub").read_bytes(), seed)
    return _require_pair(key, f"store.pub of {folder.name}")


def _require_pair(key: pqc.SealKey, public_file: str) -> pqc.SealKey:
    """Return *key* if its public half is its seed's; else ``Tampered``, naming *public_file*."""
    try:
        pqc.unseal(key, pqc.seal(key.public, b"", _PROBE), _PROBE)
    except ValueError as error:
        raise pqc.Tampered(f"{public_file} is not the public key of its seed") from error
    return key


def _pieces(file: BinaryIO, size: int) -> Iterator[bytes]:
    """Yield the next *size* bytes of *file*, a piece of at most ``_PIECE_BYTES`` at a time.

    Raises:
        OSError: The file ends before them: it got shorter since its size was taken.
    """
    while size:
        piece = file.read(min(size, _PIECE_BYTES))
        if not piece:
            raise OSError(f"{file.name} got shorter while it was read")
        size -= len(piece)
        yield piece


def _signed(sealed: Iterable[bytes], signer: pqc.SignKey, context: bytes) -> Iterator[bytes]:
    """Yield the pieces of *sealed*, then the signature of *signer* for them and its length.

    What is signed under *context* is :func:`_signed_message` of the
    pieces, taken as they pass: none of them is kept.
    """
    hasher, size = pqc.hasher(), 0
    for piece in sealed:
        hasher.update(piece)
        size += len(piece)
        yield piece
    signature = pqc.sign(signer, _signed_message(hasher.digest(), size), context)
    yield signature
    yield len(signature).to_bytes(4, "big")


def _signed_message(digest: bytes, size: int) -> bytes:
    """Return what the machine signs of a sealed stream: its *digest*, then its *size*."""
    return digest + size.to_bytes(8, "big")


def _signed_stream(
    file: BinaryIO, proofs: IO[bytes], public: bytes, context: bytes
) -> Iterator[bytes]:
    """Return the sealed stream that *file*, an open ``store.kpq``, starts with, in pieces.

    The stream is read here, from the start to its end, for its digest,
    and the signature is checked.  The pieces are read when they are
    asked for, a second time, and each is given only if it is what was
    read here (:func:`_as_first_read`).  The proof of each piece that
    tells so is written to *proofs*, an empty file of this opening's
    own, and read from it again: however large the stream, no more of
    it than a piece, and of the proofs than the file's buffer, is in
    memory.

    Raises:
        kiss.core.pqc.Tampered: The rest of the file is not the signature
            of *public* under *context* for that stream, and its length.
    """
    size = os.fstat(file.fileno()).st_size
    file.seek(max(size - _MOST_SIGNATURE_BYTES - 4, 0))
    tail = file.read()
    signature = tail[-4 - int.from_bytes(tail[-4:], "big") : -4]
    sealed = max(size - len(signature) - 4, 0)
    file.seek(0)
    hasher, secret = pqc.hasher(), os.urandom(32)
    for index, piece in enumerate(_pieces(file, sealed)):
        hasher.update(piece)
        proofs.write(pqc.encrypt(_proof_key(secret, index), b"", piece))
    if not pqc.verify(public, _signed_message(hasher.digest(), sealed), signature, context):
        raise pqc.Tampered(f"{file.name} is not what this machine signed")
    file.seek(0)
    proofs.seek(0)
    return _as_first_read(_pieces(file, sealed), secret, proofs, file.name)


def _proof_key(secret: bytes, index: int) -> bytes:
    """Return the key of the proof of piece number *index* in the opening whose key is *secret*.

    Every piece has a key of its own, so a proof is of a piece in its
    place: it does not open for the same bytes anywhere else in the file.
    """
    return pqc.derive_key(secret, index.to_bytes(8, "big"))


def _as_first_read(
    pieces: Iterator[bytes], secret: bytes, proofs: IO[bytes], name: str
) -> Iterator[bytes]:
    """Yield *pieces* of the file *name*, each once it is seen to be what was read the first time.

    *proofs* holds one for each piece as it was when the signature was
    checked, in their order, ``_PROOF_BYTES`` each: nothing, encrypted
    under the key that *secret*, the key of this one opening, gives the
    piece of that number (:func:`_proof_key`), with the piece as its
    context.  It opens only with the same piece in the same place, and
    is made and opened in a tenth of the time a digest of the piece
    takes, or less.  A piece that somebody changed or moved since is
    not given to anybody: it is not what was signed.  Neither is a piece
    whose proof is not in the file any more, or not as it was written
    there: whoever can write the one file may reach the other.

    Raises:
        kiss.core.pqc.Tampered: A piece is not what it was.
    """
    for index, piece in enumerate(pieces):
        try:
            pqc.decrypt(_proof_key(secret, index), proofs.read(_PROOF_BYTES), piece)
        except pqc.Tampered:
            raise pqc.Tampered(f"{name} changed after its signature was checked") from None
        yield piece


def _unseal(folder: Path, machine: _MachineKeys, store: Path) -> None:
    """Make the folder *store* with what is sealed in ``store.kpq`` of the user folder *folder*.

    The file is read twice: for the machine's signature first, so that
    nothing of a file this machine did not make for this user is used,
    then to open the stream, which is unpacked as it is read; what
    changed in the file between the two is not opened.  The proofs that
    tell so are in a temporary file in *folder* meanwhile, which is
    gone when this call ends, or the process.  Where that file has a
    name (on Windows while it is open, elsewhere for a moment, unless
    the file system can make a file without one), a power failure or a
    stop at that moment leaves it behind, for :func:`_sweep` to delete.

    Raises:
        kiss.core.pqc.Tampered: The file is not what this machine signed
            for this user, the user's keys are not theirs, or what is
            sealed is not the archive of a store.  What was made of
            *store* is left for the caller to delete.
    """
    name = folder.name.encode()
    with (
        open(folder / "store.kpq", "rb") as file,
        tempfile.TemporaryFile(prefix=_PROOFS, dir=folder) as proofs,
    ):
        sealed = _signed_stream(file, proofs, machine.sign.public, b"kiss-store-sig|" + name)
        key = _user_key(folder, machine)
        _unpack(pqc.unseal_stream(key, sealed, b"kiss-store|" + name), store)


def _tar(store: Path) -> Iterator[bytes]:
    """Yield the tar archive of what a sealed store keeps of the folder *store*, in pieces.

    Each file is read when the archive gets to it, so a piece of one file
    is all that is in memory.  A file is as long as it is when it is
    opened: what is appended to it while it is read is left out.

    Raises:
        OSError: A file or a folder cannot be read, or a file got shorter
            while it was read.
    """
    for member in _members(store, PurePosixPath()):
        if member.isreg():
            with open(store / member.name, "rb") as file:
                member.size = os.fstat(file.fileno()).st_size
                yield member.tobuf(tarfile.PAX_FORMAT)
                yield from _pieces(file, member.size)
            yield bytes(-member.size % tarfile.BLOCKSIZE)
        else:
            yield member.tobuf(tarfile.PAX_FORMAT)
    yield bytes(2 * tarfile.BLOCKSIZE)


def _members(store: Path, name: PurePosixPath) -> Iterator[tarfile.TarInfo]:
    """Yield a tar member for everything a sealed store keeps of the folder *name* of *store*.

    A folder and a file get their permission bits, a file also its size
    and modification time, and a link stays a link: it is never
    followed, so nothing from outside the store gets in.  Left out are a
    link that leads out of the store (:func:`_leads_outside`), the
    caches of a browser profile and what is none of the three (a socket,
    a pipe, a Windows junction).
    """
    with os.scandir(store / name) as entries:
        for entry in entries:
            status = entry.stat(follow_symlinks=False)
            inner = name / entry.name
            member = tarfile.TarInfo(str(inner))
            member.mode = status.st_mode & 0o777
            member.mtime = status.st_mtime
            if entry.is_symlink():
                if not _leads_outside(store, inner):
                    member.type = tarfile.SYMTYPE
                    member.linkname = os.readlink(entry.path)
                    yield member
            elif entry.is_dir(follow_symlinks=False) and not entry.is_junction():
                if not _is_browser_cache(inner):
                    member.type = tarfile.DIRTYPE
                    yield member
                    yield from _members(store, inner)
            elif entry.is_file(follow_symlinks=False):
                member.size = status.st_size
                yield member


def _leads_outside(store: Path, link: PurePosixPath) -> bool:
    """Return whether the link *link* of the folder *store* names something outside *store*.

    The way to what it names is gone as the operating system goes it,
    through every link on it, without leaving the store: an absolute
    target leads outside wherever it points, and so does a way that
    goes above the store at any step, even if it comes back.  The text
    of a link alone does not tell (``a/b`` may be a link to ``..``).  A
    link to nothing leads nowhere, and neither does a way of more links
    than the operating system follows: it cannot be opened.

    Args:
        store: The folder that is, or becomes, a store.
        link: A symbolic link in it, by its name from *store*.
    """
    at, ahead, links = list(link.parent.parts), [link.name], 0
    while ahead and links <= _MOST_LINKS:
        part = ahead.pop(0)
        try:
            target = PurePath(os.readlink(store.joinpath(*at, part)))
        except OSError:  # No link: a name like any other, or nothing at all.
            if part != "..":
                at.append(part)
            elif at:
                at.pop()
            else:
                return True
        else:
            if target.anchor:
                return True
            ahead[:0] = target.parts
            links += 1
    return False


def _is_browser_cache(name: PurePosixPath) -> bool:
    """Return whether the folder *name* of a store is a cache inside a browser profile."""
    parts = name.parts
    return (
        len(parts) > 1
        and parts[0].startswith("browser_profile")
        and (parts[-1] in _BROWSER_CACHES or parts[-2:] == ("Service Worker", "CacheStorage"))
    )


class _Pieces(io.RawIOBase):
    """Pieces of bytes as a file that is read once, from start to end: what ``tarfile`` reads."""

    def __init__(self, pieces: Iterator[bytes]) -> None:
        """Read from *pieces*; each is asked for only when all before it were read."""
        self._pieces = pieces
        self._rest = memoryview(b"")

    def readable(self) -> bool:
        """Return ``True``: the file can be read."""
        return True

    def readinto(self, buffer: Buffer, /) -> int:
        """Fill *buffer* from the piece in turn, as far as that goes; return 0 at the end."""
        while not self._rest:
            piece = next(self._pieces, None)
            if piece is None:
                return 0
            self._rest = memoryview(piece)
        target = memoryview(buffer).cast("B")
        count = min(len(target), len(self._rest))
        target[:count] = self._rest[:count]
        self._rest = self._rest[count:]
        return count


def _unpack(archive: Iterator[bytes], store: Path) -> None:
    """Make the folder *store* with the content of the tar *archive*, and put it on disk.

    The archive comes in pieces and is unpacked as it comes.  Only
    folders, files and links are made, each under the name the archive
    gives it from *store*, and only in a folder this call made before
    it.  A name that starts at a root or a drive is no name from
    *store*, wherever it leads, and is refused before anything is made
    of it.  So nothing is written through a link and nothing outside
    *store*, whatever names the archive holds.  A link that leads out of
    *store* (:func:`_leads_outside`) is taken away again, and no file or
    folder gets a set-id or sticky bit: an archive of this module holds
    neither.

    Raises:
        kiss.core.pqc.Tampered: The pieces are no tar archive, or one that
            holds a member this module does not write, or they end in a
            stream that was cut short.  What was made of *store* is left
            for the caller to delete.
    """
    store.mkdir(mode=0o700)
    folders = {store: 0o700}
    links: list[PurePosixPath] = []
    written: list[BinaryIO] = []
    reader = io.BufferedReader(_Pieces(archive), _PIECE_BYTES)
    try:
        # ``stream`` keeps the members out of the archive object's memory (Python 3.13);
        # typeshed has it for ``TarFile()`` only.
        with tarfile.open(fileobj=reader, mode="r|", stream=True) as tar:  # type: ignore[call-overload]
            for member in tar:
                path = store / member.name
                if PurePath(member.name).anchor or path.parent not in folders:
                    raise pqc.Tampered(f"a sealed store holds {member.name!r}, outside itself")
                if member.isdir():
                    path.mkdir(mode=0o700)
                    folders[path] = member.mode & 0o777
                elif member.isreg():
                    written.append(open(path, "xb", opener=_owner_only))
                    _unpack_file(tar, member, path, written[-1])
                    if len(written) == _SYNC_BATCH:
                        _sync_and_close(written)
                elif member.issym():
                    os.symlink(member.linkname, path)
                    links.append(PurePosixPath(member.name))
                else:
                    raise pqc.Tampered(f"a sealed store holds {member.name!r}, no file or folder")
    except tarfile.TarError as error:
        raise pqc.Tampered("a sealed store holds no tar archive") from error
    finally:
        _sync_and_close(written)
    for _ in archive:  # Only a stream that was read to its end is all that was sealed.
        pass
    for link in [link for link in links if _leads_outside(store, link)]:
        (store / link).unlink()
    for folder in reversed(folders):
        folder.chmod(folders[folder])
        _sync_folder(folder)


def _unpack_file(tar: tarfile.TarFile, member: tarfile.TarInfo, path: Path, file: BinaryIO) -> None:
    """Write *member* of *tar* into *file*, the new and empty file *path*.

    The file gets the member's content, permission bits and modification
    time.  It stays open and is not on disk yet: :func:`_sync_and_close`
    does both.
    """
    shutil.copyfileobj(cast(IO[bytes], tar.extractfile(member)), file)
    file.flush()
    path.chmod(member.mode & 0o777)
    os.utime(path, (member.mtime, member.mtime))
    if sys.platform == "linux":
        # Linux starts writing the file out now.  The fsync of a whole batch then costs
        # about one commit of the file system's journal instead of one for each file.
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _sync_and_close(files: list[BinaryIO]) -> None:
    """Put the written *files* on disk, close them and empty the list."""
    try:
        for file in files:
            os.fsync(file.fileno())
    finally:
        for file in files:
            file.close()
        files.clear()


def _write_durably(path: Path, parts: Iterable[bytes]) -> None:
    """Replace the file *path* by one holding *parts*: whole and on disk, or the old one stays.

    The parts are written as they come, into a file beside *path* that
    is made for them: what lies under its name, of an earlier try or of
    somebody else, a file or a link, is deleted and never written to.
    If one of the parts cannot be had or written, the file is deleted at
    once.
    """
    staged = path.with_name(path.name + ".new")
    staged.unlink(missing_ok=True)
    try:
        with open(staged, "xb", opener=_owner_only) as file:
            for part in parts:
                file.write(part)
            file.flush()
            os.fsync(file.fileno())
        os.replace(staged, path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    _sync_folder(path.parent)


def _owner_only(path: str, flags: int) -> int:
    """Open *path* for ``open()``, never through a link; a file it makes is its owner's alone."""
    return os.open(path, flags | _NO_LINK, 0o600)


def _sync_folder(folder: Path) -> None:
    """Put the names in *folder* on disk.  Windows cannot open a folder, and keeps them itself."""
    if os.name == "nt":
        return
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
