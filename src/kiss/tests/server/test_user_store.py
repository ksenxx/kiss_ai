# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the sealed stores of a machine's guests, on real files with real cryptography.

Every test has a machine home of its own under ``tmp_path`` and uses
:class:`kiss.server.user_store.UserStores` as the daemon does.  Two
daemons on one machine home are two ``UserStores`` on it, or two
processes: the lock that says which daemon has a store open belongs to
the open lock file, so two objects in one process shut each other out as
two processes do.  A crash is an object that is dropped with a store
open, or a process that is killed while it works; a forged archive is
sealed and signed with the keys the machine really has.

Four cases of the module cannot occur on the machines these tests run
on: ``available()`` for a ``cryptography`` without the post-quantum
algorithms (the installed one has them), unpacking without
``os.posix_fadvise``, ``_sync_folder`` and the checks of who owns a file
on Windows, where a folder cannot be opened and a mode says nothing, and
a key, a machine home or a ``users/`` that belongs to another account of
the machine (the tests have one account; what is no folder or no file of
this account takes the same branch).  One case has no test: the sealer
giving back a lock on a sealed store.  Only a task stopped between two
particular instructions of ``acquire`` leaves such a lock behind.

The tests that take a folder's read or search permission away are
skipped for root, whom no mode stops.

The threads that the stop tests stop run without a trace function
(:func:`use_until_stopped` says why).  So ``coverage`` with its C tracer,
which the project's settings select, does not see what only they do: a
store that stays its daemon's when a task is stopped as it enters it
(the branch of ``_opened`` that does not let go).  With
``COVERAGE_CORE=sysmon`` and ``--concurrency=thread`` it is seen.
"""

from __future__ import annotations

import contextvars
import errno
import filecmp
import functools
import io
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import BinaryIO

import pytest

from kiss.core import pqc, user_context
from kiss.core.config import kiss_home, machine_home
from kiss.server import user_store
from kiss.server.user_store import UserStores
from kiss.tests.conftest import is_root, posix_only, wait_for
from kiss.tests.lock_injection import inject

pytestmark = posix_only("a store keeps file modes and symbolic links and leaves out named pipes")
stopped_by_modes = pytest.mark.skipif(is_root(), reason="root reads and lists whatever the mode")

ALICE, BOB = "alice@example.com", "bob@example.com"
SECRET = b"sk-marker-7f3a9c51e2d8"
"""An API key no sealed file may show, as content or as a name."""
SEALED = ["home", "home/work", "store.key", "store.kpq", "store.pub"]
"""What the folder of a user holds while the store is sealed."""
KEY_FILES = ["machine.kem", "machine.kem.pub", "machine.sig", "machine.sig.pub"]
"""What ``keys/`` of a machine home holds."""
BROWSER_CACHES = [
    "Default/Cache",
    "Default/Code Cache",
    "Default/Media Cache",
    "Default/GPUCache",
    "Default/DawnWebGPUCache",
    "Default/DawnGraphiteCache",
    "Default/Shared Dictionary",
    "Default/Service Worker/CacheStorage",
    "ShaderCache",
    "GrShaderCache",
    "GraphiteDawnCache",
    "GPUPersistentCache",
    "CertificateRevocation",
    "component_crx_cache",
    "extensions_crx_cache",
    "Crashpad",
]
"""Folders of a Chromium profile that the browser fills again by itself."""
BROWSER_DATA = [
    "Default/Cookies",
    "Default/Login Data",
    "Default/Preferences",
    "Default/Local Storage/leveldb/000003.log",
    "Default/IndexedDB/https_example.com_0.indexeddb.leveldb/000003.log",
    "Default/Service Worker/Database/LOG",
    "Local State",
]
"""Files of a Chromium profile that hold the user's sign-ins, site data and settings."""
LINKS_OUT = ["links/outside", "links/above", "links/through", "links/back"]
"""Links :func:`fill` makes that lead out of the store, each in another way."""
LEFT_OUT = [
    "pipe",
    *LINKS_OUT,
    *(f"browser_profile/{cache}" for cache in BROWSER_CACHES),
    "browser_profile_work/GPUCache",
]
"""What :func:`fill` puts into a store and a sealed store does not keep."""
SEGMENT = 64 * 1024
"""How many bytes of a store's archive one segment of its sealed stream holds."""
PIECE = 2**20
"""How many bytes of a sealed store an opener reads, and makes a proof of, at a time."""
MOST_SECONDS = 30.0
"""How long sealing or opening 50 MB may take on a machine that is busy with other tests."""
MOST_MEMORY = 16 * 2**20
"""More bytes than sealing or opening a store keeps in Python objects, whatever its files hold."""
STOPS = 200
"""How many times a test stops a thread that uses a store, each time a little later."""
COUNTING_DAEMON = """
import os, sys
from pathlib import Path
from kiss.server.user_store import UserStores

stores = UserStores(Path(sys.argv[1]))
print("ready", flush=True)
while True:
    count = stores.acquire(sys.argv[2]) / "count.txt"
    reached = int(count.read_text()) + 1 if count.exists() else 1
    count.with_name("count.new").write_text(str(reached))
    os.replace(count.with_name("count.new"), count)
    stores.release(sys.argv[2])
    stores.seal_all()
    print(reached, flush=True)
"""
"""A daemon that counts in a guest's store and seals it after every step, until it is killed.

Its arguments are the machine home and the guest.  After each seal it says how far it got.
"""


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``KISS_HOME`` at a machine home of the test's own, not made yet, and return it."""
    home = tmp_path / "machine"
    monkeypatch.setenv("KISS_HOME", str(home))
    return home


@pytest.fixture
def stores(machine: Path) -> UserStores:
    """Return the stores of the test's machine home."""
    return UserStores()


def folder_of(machine: Path, user: str) -> Path:
    """Return the folder of *user* under the machine home *machine*."""
    return machine / "users" / user_store.slug(user)


def left_open_by_a_dead_daemon(user: str) -> Path:
    """Return the store of *user*, left open by a daemon that is no more.

    Its lock on the store went with it, as a dead process's does: here with the object.
    """
    return UserStores().acquire(user)


def seal_now(stores: UserStores) -> None:
    """Seal what nobody holds, as the sealer does once the idle time has passed."""
    stores.seal_idle(time.monotonic() + user_store.IDLE_SECONDS)


def modes(root: Path) -> dict[str, int]:
    """Return the permission bits of everything under *root*, by name."""
    return {
        path.relative_to(root).as_posix(): stat.S_IMODE(path.lstat().st_mode)
        for path in root.rglob("*")
    }


def snapshot(root: Path) -> dict[str, tuple[object, ...]]:
    """Return everything under *root*: each folder, file and link with what makes it what it is."""
    found: dict[str, tuple[object, ...]] = {}
    for path in root.rglob("*"):
        status = path.lstat()
        mode = stat.S_IMODE(status.st_mode)
        if path.is_symlink():
            entry: tuple[object, ...] = ("link", os.readlink(path))
        elif path.is_dir():
            entry = ("folder", mode)
        elif path.is_file():
            entry = ("file", mode, path.read_bytes(), round(status.st_mtime, 3))
        else:
            entry = ("other",)
        found[path.relative_to(root).as_posix()] = entry
    return found


def write(path: Path, content: bytes, mode: int = 0o600) -> None:
    """Make the file *path* with *content* and *mode*, and the folders above it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(mode)


def fill(store: Path, outside: Path) -> None:
    """Put one of everything a guest's KISS home may hold into *store*.

    Args:
        store: The open store.
        outside: A folder that is not in the store, for a link to point at.
    """
    write(store / "api_keys.env", b"OPENAI_API_KEY=" + SECRET + b"\n", 0o640)
    os.utime(store / "api_keys.env", (1_600_000_000.25, 1_600_000_000.25))
    write(store / "mcp_auth" / "token.json", b'{"access_token": "t"}')
    (store / "mcp_auth").chmod(0o750)
    write(store / "bin" / "run.sh", b"#!/bin/sh\n", 0o755)
    write(store / "bin" / "set-id.sh", b"#!/bin/sh\n", 0o6755)
    (store / "sticky").mkdir()
    (store / "sticky").chmod(0o3750)
    write(store / "memories" / f"{SECRET.decode()}.md", bytes(range(256)) * 300)
    write(store / "memories" / ("né" * 60 + ".md"), b"a long name, not ASCII")
    write(store / "memories" / "Cache" / "kept.md", b"a folder called Cache, not a browser's")
    write(store / "empty.txt", b"")
    (store / "empty").mkdir()
    for index in range(40):
        write(store / "many" / f"{index:02}.txt", str(index).encode())
    write(store / "read_only" / "kept.txt", b"cannot be changed", 0o444)
    (store / "read_only").chmod(0o555)
    write(outside / "owner.txt", b"the owner's file")
    (store / "links").mkdir()
    os.symlink("../api_keys.env", store / "links" / "inside")
    os.symlink("nowhere", store / "links" / "dangling")
    os.symlink("..", store / "links" / "up")
    os.symlink("circle", store / "links" / "circle")
    os.symlink(outside, store / "links" / "outside")
    os.symlink("../..", store / "links" / "above")
    os.symlink("up/../..", store / "links" / "through")  # by its text alone it stays inside
    os.symlink(store / "api_keys.env", store / "links" / "back")
    os.mkfifo(store / "pipe")
    for cache in BROWSER_CACHES:
        write(store / "browser_profile" / cache / "data_0", b"cached")
    for data in BROWSER_DATA:
        write(store / "browser_profile" / data, b"kept")
    write(store / "browser_profile" / "Default" / "Code Cache" / "js" / "index", b"cached")
    write(store / "browser_profile_work" / "GPUCache" / "data_2", b"cached")
    write(store / "browser_profile_work" / "Preferences", b"{}")


def is_left_out(name: str) -> bool:
    """Return whether a sealed store does not keep *name* of what :func:`fill` made."""
    return any(name == out or name.startswith(out + "/") for out in LEFT_OUT)


def as_kept(entry: tuple[object, ...]) -> tuple[object, ...]:
    """Return the *entry* of a :func:`snapshot` as a store keeps it: no set-id or sticky bit."""
    if len(entry) > 1 and isinstance(entry[1], int):
        return (entry[0], entry[1] & 0o777, *entry[2:])
    return entry


def test_a_slug_is_readable_unique_and_a_safe_name(stores: UserStores) -> None:
    """The folder name of a user is the contract's: the address made safe, and its digest."""
    assert user_store.slug(ALICE) == "alice_example.com-" + pqc.digest(ALICE.encode())[:16]
    assert user_store.slug("  Alice@Example.COM ") == user_store.slug(ALICE)
    assert re.fullmatch(r"\.\._[a-z0-9._-]+-[0-9a-f]{16}", user_store.slug("../Éve+x@exämple.com"))
    assert user_store.slug("a+b@example.com") != user_store.slug("a_b@example.com")
    assert len(user_store.slug("a" * 300 + "@example.com")) == 100 + 1 + 16
    for call in (user_store.slug, stores.context, stores.acquire, stores.release, stores.forget):
        with pytest.raises(ValueError, match="only a user with an e-mail address has a store"):
            call("  ")


def test_a_new_user_gets_keys_an_empty_store_and_a_home(machine: Path, stores: UserStores) -> None:
    """The first acquire makes the machine's keys, the user's keys, an empty store and a home."""
    stores.seal_idle()
    assert not machine.exists()
    assert stores.available() == ""
    store = stores.acquire("Alice@Example.com")
    name = f"users/{user_store.slug(ALICE)}"
    assert store == machine / name / "store"
    assert stores.context("Alice@Example.com") == user_context.UserContext(
        ALICE, store, machine / name / "home"
    )
    assert modes(machine) == {
        "keys": 0o700,
        "keys/machine.kem": 0o600,
        "keys/machine.kem.pub": 0o600,
        "keys/machine.sig": 0o600,
        "keys/machine.sig.pub": 0o600,
        "users": 0o700,
        name: 0o700,
        f"{name}.lock": 0o600,
        f"{name}/home": 0o700,
        f"{name}/home/work": 0o700,
        f"{name}/store": 0o700,
        f"{name}/store.key": 0o600,
        f"{name}/store.open": 0o600,
        f"{name}/store.pub": 0o600,
    }


def test_a_sealed_store_reopens_as_it_was(
    machine: Path, stores: UserStores, tmp_path: Path
) -> None:
    """Sealing leaves no plaintext and shows no secret; reopening gives every byte and mode back."""
    store = stores.acquire(ALICE)
    fill(store, tmp_path / "outside")
    before = snapshot(store)
    stores.release(ALICE)
    seal_now(stores)
    folder = folder_of(machine, ALICE)
    assert modes(folder) == dict.fromkeys(SEALED, 0o600) | {"home": 0o700, "home/work": 0o700}
    for path in machine.rglob("*"):
        assert SECRET.decode() not in path.name
        assert path.is_dir() or SECRET not in path.read_bytes()
    assert stores.acquire(ALICE) == store
    after = snapshot(store)
    assert after == {
        name: as_kept(entry) for name, entry in before.items() if not is_left_out(name)
    }
    # A link that leads out of the store, by whatever way, is not kept; the others are.
    assert {before[name][0] for name in LINKS_OUT} == {"link"}
    kept = {"links/inside", "links/dangling", "links/up", "links/circle"}
    assert {name for name in after if name.startswith("links/")} == kept
    # Neither is a bit that makes a program run as somebody else, or a folder special.
    assert (before["bin/set-id.sh"][1], before["sticky"][1]) == (0o6755, 0o3750)
    assert (after["bin/set-id.sh"][1], after["sticky"][1]) == (0o755, 0o750)
    assert after["memories/Cache/kept.md"][0] == after["api_keys.env"][0] == "file"
    assert after["api_keys.env"][3] == 1_600_000_000.25
    for data in BROWSER_DATA:
        assert after[f"browser_profile/{data}"][:3] == ("file", 0o600, b"kept")
    assert set(before) - set(after) > set(LEFT_OUT)
    stores.forget(ALICE)
    assert not folder.exists()


def test_holders_are_counted_and_an_idle_store_is_sealed(machine: Path, stores: UserStores) -> None:
    """A store is sealed only when the connection and the task let go and the idle time passed."""
    folder = folder_of(machine, ALICE)
    with pytest.raises(RuntimeError, match="released but not held"):
        stores.release(ALICE)
    store = stores.acquire(ALICE)
    assert stores.acquire(ALICE) == store
    stores.release(ALICE)
    seal_now(stores)
    assert store.is_dir()
    stores.release(ALICE)
    stores.seal_idle()
    stores.seal_idle(time.monotonic() + user_store.IDLE_SECONDS - 5)
    assert store.is_dir()
    seal_now(stores)
    assert sorted(modes(folder)) == SEALED
    assert list((machine / "users").iterdir()) == [folder]
    with pytest.raises(RuntimeError, match="released but not held"):
        stores.release(ALICE)


def note_home(seen: list[Path]) -> None:
    """Append the KISS home of the calling thread to *seen*."""
    seen.append(kiss_home())


def test_kiss_home_is_the_store_while_the_store_is_used(machine: Path, stores: UserStores) -> None:
    """``use`` holds the store and enters the guest context: ``kiss_home()`` is the store.

    A thread sees it only when it is started through ``run_in``.  A plain
    thread sees the machine home: how Python behaves today
    (``sys.flags.thread_inherit_context`` is 0), stated so that a change
    of it is noticed.  A process that has the backstops of a daemon
    installed (``inherit_in_threads``, for good: an earlier test of this
    process may have started one) starts a plain thread for its
    starter's guest instead, which is what is then expected here.
    """
    seen: list[Path] = []
    with stores.use(ALICE) as ctx:
        assert ctx == stores.context(ALICE) == user_context.current()
        assert kiss_home() == ctx.store and ctx.store.is_dir()
        assert machine_home() == machine
        for thread in (
            threading.Thread(target=user_context.run_in, args=(ctx, note_home, seen)),
            threading.Thread(target=note_home, args=(seen,)),
        ):
            thread.start()
            thread.join()
        seal_now(stores)
        assert ctx.store.is_dir()
    inherits = threading.Thread.start is not user_context._thread_start
    assert seen == [ctx.store, ctx.store if inherits else machine]
    assert kiss_home() == machine and user_context.current() is None
    with pytest.raises(RuntimeError, match="the block failed"), stores.use(ALICE):
        raise RuntimeError("the block failed")
    assert kiss_home() == machine
    seal_now(stores)
    assert not ctx.store.exists()


def flip(path: Path, index: int) -> None:
    """Change one bit of the byte *index* of the file *path*."""
    content = bytearray(path.read_bytes())
    content[index] ^= 1
    path.write_bytes(content)


def changed_header(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Change the first byte of Alice's sealed store."""
    flip(alice / "store.kpq", 0)


def changed_ciphertext(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Change a byte in the middle of Alice's sealed store."""
    flip(alice / "store.kpq", 4000)


def changed_signature(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Change a byte of the signature at the end of Alice's sealed store."""
    flip(alice / "store.kpq", -100)


def no_signature(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Leave only the sealed bytes of Alice's store: no signature and no length of one."""
    sealed = (alice / "store.kpq").read_bytes()
    (alice / "store.kpq").write_bytes(sealed[: -4 - int.from_bytes(sealed[-4:], "big")])


def longer_signature_than_file(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Make Alice's sealed store say its signature is longer than the file."""
    sealed = (alice / "store.kpq").read_bytes()
    (alice / "store.kpq").write_bytes(sealed[:-4] + len(sealed).to_bytes(4, "big"))


def nothing(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Empty Alice's sealed store."""
    (alice / "store.kpq").write_bytes(b"")


def store_of_bob(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Put Bob's sealed store in the place of Alice's."""
    shutil.copy(bob / "store.kpq", alice / "store.kpq")


def public_key_of_bob(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Put Bob's public key in the place of Alice's."""
    shutil.copy(bob / "store.pub", alice / "store.pub")


def private_key_of_bob(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Put Bob's sealed private key in the place of Alice's."""
    shutil.copy(bob / "store.key", alice / "store.key")


def alice_of_another_machine(alice: Path, bob: Path, elsewhere: Path) -> None:
    """Put what another machine keeps for the same address in the place of Alice's files."""
    for name in ("store.kpq", "store.pub", "store.key"):
        shutil.copy(elsewhere / name, alice / name)


@pytest.mark.parametrize(
    "damage",
    [
        changed_header,
        changed_ciphertext,
        changed_signature,
        no_signature,
        longer_signature_than_file,
        nothing,
        store_of_bob,
        public_key_of_bob,
        private_key_of_bob,
        alice_of_another_machine,
    ],
)
def test_a_store_that_is_not_what_the_machine_sealed_is_refused(
    machine: Path, stores: UserStores, tmp_path: Path, damage: Callable[[Path, Path, Path], None]
) -> None:
    """A changed or swapped file is refused, nothing of it is unpacked, and the store survives."""
    other_machine = UserStores(tmp_path / "other")
    for owner, user in ((stores, ALICE), (stores, BOB), (other_machine, ALICE)):
        write(owner.acquire(user) / "note.txt", f"of {user}".encode())
        owner.release(user)
        seal_now(owner)
    alice = folder_of(machine, ALICE)
    genuine = {
        name: (alice / name).read_bytes() for name in ("store.kpq", "store.pub", "store.key")
    }
    damage(alice, folder_of(machine, BOB), folder_of(tmp_path / "other", ALICE))
    with pytest.raises(pqc.Tampered):
        stores.acquire(ALICE)
    assert sorted(modes(alice)) == SEALED
    with pytest.raises(RuntimeError, match="released but not held"):
        stores.release(ALICE)
    for name, content in genuine.items():
        (alice / name).write_bytes(content)
    assert (stores.acquire(ALICE) / "note.txt").read_bytes() == b"of alice@example.com"


def member(
    name: str, kind: bytes = tarfile.REGTYPE, link: str = "", mtime: float = 0, mode: int = 0o644
) -> tarfile.TarInfo:
    """Return the tar member *name* of *kind* and *mode*, pointing at *link* if it is a link."""
    info = tarfile.TarInfo(name)
    info.type, info.linkname, info.mtime, info.mode = kind, link, mtime, mode
    return info


def signed_message(sealed: bytes) -> bytes:
    """Return what the machine signs of the *sealed* stream of a store: its digest and length."""
    return bytes.fromhex(pqc.digest(sealed)) + len(sealed).to_bytes(8, "big")


def forge(machine: Path, user: str, archive: bytes, cut: int = 0) -> None:
    """Make *archive* the sealed store of *user*, sealed and signed with the machine's own keys.

    What a wrong packer of a later version would write, or somebody who has the machine's
    keys.  The sealed stream loses its last *cut* bytes before it is signed.
    """
    folder = folder_of(machine, user)
    name = folder.name.encode()
    keys = machine / "keys"
    signer = pqc.SignKey(
        (keys / "machine.sig.pub").read_bytes(), (keys / "machine.sig").read_bytes()
    )
    public = (folder / "store.pub").read_bytes()
    stream = b"".join(pqc.seal_stream(public, [archive], b"kiss-store|" + name))
    sealed = stream[: len(stream) - cut]
    signature = pqc.sign(signer, signed_message(sealed), b"kiss-store-sig|" + name)
    (folder / "store.kpq").write_bytes(sealed + signature + len(signature).to_bytes(4, "big"))


def tar_of(members: list[tarfile.TarInfo]) -> bytes:
    """Return a tar archive of *members*, each file holding the word ``evil``."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for info in members:
            info.size = 4 if info.isreg() else 0
            tar.addfile(info, io.BytesIO(b"evil"))
    return buffer.getvalue()


def test_an_archive_that_reaches_outside_the_store_is_refused(
    machine: Path, stores: UserStores, tmp_path: Path
) -> None:
    """Unpacking writes only folders, files and links, and only inside the store it makes."""
    stores.acquire(ALICE)
    stores.release(ALICE)
    seal_now(stores)
    outside = tmp_path / "outside"
    outside.mkdir()
    # A name from the root is no name in the store, even one that leads into the folder the
    # archive is unpacked into: there a link would be judged by where its name is on the disk.
    staging = folder_of(machine, ALICE) / "store.new"
    hostile = [
        tar_of([member("../evil")]),
        tar_of([member(str(outside / "evil"))]),
        tar_of([member(str(staging / "evil"))]),
        tar_of([member(str(staging / "evil"), tarfile.SYMTYPE, "..")]),
        tar_of([member("link", tarfile.SYMTYPE, str(outside)), member("link/evil")]),
        tar_of([member("folder", tarfile.DIRTYPE), member("folder/../../evil")]),
        tar_of([member("fine"), member("evil", tarfile.LNKTYPE, "fine")]),
        tar_of([member("evil", tarfile.FIFOTYPE)]),
        tar_of([member("fine"), member("evil")])[:1000],
        b"not a tar archive",
    ]
    for archive in hostile:
        forge(machine, ALICE, archive)
        with pytest.raises(pqc.Tampered):
            stores.acquire(ALICE)
        assert sorted(modes(folder_of(machine, ALICE))) == SEALED
        assert not list(tmp_path.rglob("evil"))
    # Whatever stops the unpacking, here a time no file can have, what was unpacked is deleted.
    forge(machine, ALICE, tar_of([member("fine", mtime=1e30)]))
    with pytest.raises(OverflowError):
        stores.acquire(ALICE)
    assert sorted(modes(folder_of(machine, ALICE))) == SEALED
    # A whole archive is not enough: the stream that holds it has to be whole as well.  Here
    # three segments, the archive in the first; the stream is refused without the last one.
    whole = tar_of([member("fine")])
    padded = whole + bytes(3 * SEGMENT - len(whole))
    forge(machine, ALICE, padded, cut=SEGMENT + 16)
    with pytest.raises(pqc.Tampered):
        stores.acquire(ALICE)
    assert sorted(modes(folder_of(machine, ALICE))) == SEALED
    forge(machine, ALICE, padded)
    assert (stores.acquire(ALICE) / "fine").read_bytes() == b"evil"
    # What an archive of this module never holds is not made either: a link that leads out of
    # the store, by its target or through another link, and a set-id or sticky bit.
    stores.release(ALICE)
    seal_now(stores)
    never_sealed = [
        member("program", mode=0o6755),
        member("folder", tarfile.DIRTYPE, mode=0o3750),
        member("out", tarfile.SYMTYPE, str(outside)),
        member("folder/up", tarfile.SYMTYPE, ".."),
        member("above", tarfile.SYMTYPE, "folder/up/.."),
        member("in", tarfile.SYMTYPE, "folder/up/program"),
    ]
    forge(machine, ALICE, tar_of(never_sealed))
    restored = snapshot(stores.acquire(ALICE))
    assert {name: entry[:2] for name, entry in restored.items()} == {
        "program": ("file", 0o755),
        "folder": ("folder", 0o750),
        "folder/up": ("link", ".."),
        "in": ("link", "folder/up/program"),
    }


def acquire_or_error(stores: UserStores, outcome: list[object]) -> None:
    """Append Alice's store to *outcome*, or the error that acquiring it raised."""
    try:
        outcome.append(stores.acquire(ALICE))
    except Exception as error:
        outcome.append(error)


def is_read(pipe: Path) -> bool:
    """Return whether somebody has the named pipe *pipe* open to read it."""
    try:
        os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
    except OSError:
        return False
    return True


def opened_unread(pipe: Path) -> int:
    """Return the named pipe *pipe* open for writing though nobody reads it.

    A pipe opens for writing without a wait only while somebody has it
    open for reading: here this function has, for that moment.
    """
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    try:
        return os.open(pipe, os.O_WRONLY | os.O_NONBLOCK)
    finally:
        os.close(reader)


@contextmanager
def opener_at_the_key(stores: UserStores, folder: Path) -> Iterator[list[object]]:
    """Open Alice's store on a thread of its own and run the block while it waits for the key.

    ``store.key`` in *folder*, Alice's, is a named pipe meanwhile, and
    the file is kept beside it.  The opener reads the key right after it
    has read the archive once and checked the signature, so it waits
    there with all it keeps for the second reading: the moment somebody
    who can write the user's folder would choose.  It gets the key when
    the block ends, and the file is put back.

    The helper has the pipe open for writing from before the opener
    starts until the file is back in its place, and opens nothing to
    end.  So the opener does not wait to open the pipe while the pipe
    has its name, only to read it, and it reads to the end when the
    helper lets go, whatever failed before: no key if the helper did
    not see it there in time or the block left it none, and then it
    fails.  One that comes when the pipe is gone reads the file.  The
    thread is a daemon's all the same: should anything hold it yet, it
    does not keep the tests from ending.

    Yields:
        What holds, once the block has ended, the store or the error of opening it.
    """
    key = (folder / "store.key").read_bytes()
    outcome: list[object] = []
    opener = threading.Thread(target=acquire_or_error, args=(stores, outcome), daemon=True)
    pipe: list[int] = []
    os.rename(folder / "store.key", folder / "store.key.kept")
    try:
        os.mkfifo(folder / "store.key", 0o600)
        pipe.append(opened_unread(folder / "store.key"))
        opener.start()
        assert wait_for(functools.partial(is_read, folder / "store.key"))
        yield outcome
        os.write(pipe[0], key)
    finally:
        try:
            os.replace(folder / "store.key.kept", folder / "store.key")
        finally:
            for descriptor in pipe:
                os.close(descriptor)
            if opener.is_alive():
                opener.join(timeout=MOST_SECONDS)


def test_what_changes_after_the_signature_was_checked_is_not_opened(
    machine: Path, stores: UserStores
) -> None:
    """An archive rewritten in place between the check of its signature and its opening is refused.

    What is put in its place is a whole stream, sealed to the user's
    public key as anybody who has that key can seal one: only the
    machine's signature tells it from the user's own.  The archives are
    longer than what Python keeps in memory of a file it reads (8 MiB
    at most), so the opener gets the changed bytes from the disk.
    """
    stores.acquire(ALICE)
    stores.release(ALICE)
    seal_now(stores)
    folder = folder_of(machine, ALICE)
    rest = bytes(9 * PIECE)
    forge(machine, ALICE, tar_of([member("forged!")]) + rest)
    forged = (folder / "store.kpq").read_bytes()
    forge(machine, ALICE, tar_of([member("genuine")]) + rest)
    genuine = (folder / "store.kpq").read_bytes()
    stream = len(genuine) - 4 - int.from_bytes(genuine[-4:], "big")
    with opener_at_the_key(stores, folder) as outcome:
        with open(folder / "store.kpq", "r+b") as archive:
            archive.write(forged[:stream])
    assert isinstance(outcome[0], pqc.Tampered), outcome
    assert "changed after its signature was checked" in str(outcome[0])
    assert sorted(modes(folder)) == SEALED
    (folder / "store.kpq").write_bytes(genuine)
    assert sorted(modes(stores.acquire(ALICE))) == ["genuine"]


def unnamed_file_in(folder: Path) -> Path:
    """Return a way to the file without a name that this process has open in *folder* (Linux).

    ``/proc`` shows what a process has open, and of a file that has no
    name, or none any more, the folder it is in.
    """
    for way in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(way)
        except OSError:  # What listed the folder, closed since.
            continue
        if target.endswith(" (deleted)") and Path(target).parent == folder:
            return way
    raise AssertionError(f"no file without a name is open in {folder}")


def exchange_the_first_two(file: BinaryIO, size: int) -> None:
    """Exchange the first *size* bytes of *file* with the *size* bytes that follow them."""
    first, second = file.read(size), file.read(size)
    file.seek(0)
    file.write(second + first)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc to reach the proofs")
def test_a_piece_is_not_opened_in_the_place_of_another_though_its_proof_moved_with_it(
    machine: Path, stores: UserStores
) -> None:
    """Pieces exchanged after the signature was checked are refused though their proofs are too.

    What the opener keeps of its first reading, a proof of each piece,
    is in a file, and whoever can write the user's folder may reach it
    as well as the archive.  A proof is of a piece in its place: with
    the first two pieces of the archive exchanged, and their proofs with
    them, each piece meets its own proof and is refused all the same,
    before anything is opened.
    """
    stores.acquire(ALICE)
    stores.release(ALICE)
    seal_now(stores)
    folder = folder_of(machine, ALICE)
    forge(machine, ALICE, tar_of([member("genuine")]) + bytes(9 * PIECE))
    genuine = (folder / "store.kpq").read_bytes()
    pieces = -(-(len(genuine) - 4 - int.from_bytes(genuine[-4:], "big")) // PIECE)
    with opener_at_the_key(stores, folder) as outcome:
        with open(folder / "store.kpq", "r+b") as archive:
            exchange_the_first_two(archive, PIECE)
        with open(unnamed_file_in(folder), "r+b") as proofs:
            exchange_the_first_two(proofs, os.fstat(proofs.fileno()).st_size // pieces)
    assert isinstance(outcome[0], pqc.Tampered), outcome
    assert "changed after its signature was checked" in str(outcome[0])
    assert sorted(modes(folder)) == SEALED
    (folder / "store.kpq").write_bytes(genuine)
    assert sorted(modes(stores.acquire(ALICE))) == ["genuine"]


def test_what_is_not_a_store_is_deleted_and_never_sealed(
    machine: Path, stores: UserStores, tmp_path: Path
) -> None:
    """A ``store/`` nobody opened and the leftovers of an interrupted open or seal are deleted."""
    store = stores.acquire(ALICE)
    write(store / "note.txt", b"sealed")
    stores.release(ALICE)
    seal_now(stores)
    folder = folder_of(machine, ALICE)
    archive = (folder / "store.kpq").read_bytes()
    for name in ("store", "store.new", "store.old"):
        write(folder / name / "late" / "token.json", b"written without holding the store")
    write(folder / "store.kpq.new", b"half an archive")
    write(machine / "users" / "notes.txt", b"no user's folder")
    write(tmp_path / "elsewhere" / "store" / "kept.txt", b"not under users/")
    os.symlink(tmp_path / "elsewhere", machine / "users" / "link")
    stores.recover()
    assert sorted(modes(folder)) == SEALED
    assert (folder / "store.kpq").read_bytes() == archive
    assert (tmp_path / "elsewhere" / "store" / "kept.txt").exists()
    # The proofs of an opening have a file of their own, with a name on some systems.
    write(folder / "store.proofs-left", b"of an opening that a power failure ended")
    stores.recover()
    assert sorted(modes(folder)) == SEALED
    write(folder / "store" / "late.txt", b"written without holding the store")
    assert stores.acquire(ALICE) == store
    assert sorted(modes(store)) == ["note.txt"]
    shutil.rmtree(store)
    stores.release(ALICE)
    assert stores.acquire(ALICE) == store
    assert (store / "note.txt").read_bytes() == b"sealed"


def test_a_store_left_open_by_a_crash_is_sealed_at_the_next_start(machine: Path) -> None:
    """``recover`` seals what a dead daemon left open, with what was last written to it."""
    write(left_open_by_a_dead_daemon(ALICE) / "note.txt", b"written before the crash")
    restarted = UserStores()
    held = restarted.acquire(BOB)
    restarted.recover()
    assert sorted(modes(folder_of(machine, ALICE))) == SEALED
    assert held.is_dir()
    assert (restarted.acquire(ALICE) / "note.txt").read_bytes() == b"written before the crash"


def test_keys_without_an_archive_are_a_lost_store_not_a_new_user(
    machine: Path, stores: UserStores, tmp_path: Path
) -> None:
    """A store whose archive is gone is refused with its keys untouched, and opens when it is back.

    Only a lost archive leaves keys without a store: a new user's keys
    are made once the empty store is open, and a store whose daemon
    died before it had them, both or the second, gets them when the
    next daemon seals it.
    """
    write(stores.acquire(ALICE) / "note.txt", b"sealed")
    stores.release(ALICE)
    seal_now(stores)
    folder = folder_of(machine, ALICE)
    keys = {name: (folder / name).read_bytes() for name in ("store.pub", "store.key")}
    os.rename(folder / "store.kpq", tmp_path / "saved.kpq")
    for _ in range(2):
        with pytest.raises(pqc.Tampered, match="is gone, its keys are not"):
            stores.acquire(ALICE)
        stores.recover()
    assert {name: (folder / name).read_bytes() for name in keys} == keys
    assert sorted(modes(folder)) == [name for name in SEALED if name != "store.kpq"]
    os.rename(tmp_path / "saved.kpq", folder / "store.kpq")
    assert (stores.acquire(ALICE) / "note.txt").read_bytes() == b"sealed"

    cut_short = {BOB: ["store.pub", "store.key"], "carol@example.com": ["store.key"]}
    for user, not_made in cut_short.items():
        store = left_open_by_a_dead_daemon(user)
        write(store / "note.txt", user.encode())
        for name in not_made:
            (store.parent / name).unlink()
    restarted = UserStores()
    restarted.recover()
    assert restarted.unsealed() == {}
    for user in cut_short:
        assert sorted(modes(folder_of(machine, user))) == SEALED
        assert (restarted.acquire(user) / "note.txt").read_bytes() == user.encode()


def acquire_and_read(stores: UserStores, read: list[bytes]) -> None:
    """Append Alice's ``note.txt`` to *read*, once *stores* has her store."""
    read.append((stores.acquire(ALICE) / "note.txt").read_bytes())


def test_a_store_is_open_in_one_daemon_at_a_time(machine: Path, stores: UserStores) -> None:
    """A second daemon on the machine home leaves alone what the first has open, and waits."""
    note = stores.acquire(ALICE) / "note.txt"
    write(note, b"of the first daemon")
    impatient = UserStores(wait=0.2)
    impatient.recover()
    seal_now(impatient)
    impatient.seal_all()
    for refused in (impatient.acquire, impatient.forget):
        with pytest.raises(TimeoutError, match="is open in another daemon on this machine"):
            refused(ALICE)
    assert note.read_bytes() == b"of the first daemon"
    read: list[bytes] = []
    waiter = threading.Thread(target=acquire_and_read, args=(UserStores(), read))
    waiter.start()
    time.sleep(0.3)  # It waits by now, on the lock file that the first daemon is about to delete.
    assert read == []
    stores.release(ALICE)
    seal_now(stores)
    waiter.join(timeout=30)
    assert read == [b"of the first daemon"]


def counting_daemon(machine: Path) -> subprocess.Popen[str]:
    """Start a :data:`COUNTING_DAEMON` for Alice on the machine home *machine*."""
    return subprocess.Popen(
        [sys.executable, "-c", COUNTING_DAEMON, str(machine), ALICE],
        stdout=subprocess.PIPE,
        text=True,
    )


def test_daemons_killed_at_any_moment_lose_nothing_they_sealed(machine: Path) -> None:
    """Two daemons count in one store and are killed while they make keys, open, write or seal.

    No step is counted twice, so they never had the store at once, and what recovers is what
    the last of them sealed, or one step more for each that was killed before it could say so.
    """
    folder, least = folder_of(machine, ALICE), 0
    for delay in (0.0, 0.004, 0.008, 0.015, 0.03, 0.06, 0.25):
        daemons = [counting_daemon(machine), counting_daemon(machine)]
        for daemon in daemons:
            assert daemon.stdout is not None and daemon.stdout.readline() == "ready\n"
        time.sleep(delay)
        for daemon in daemons:
            daemon.kill()
        counted = [int(count) for daemon in daemons for count in daemon.communicate()[0].split()]
        assert len(set(counted)) == len(counted) and min(counted, default=least + 1) > least
        least = max(counted, default=least)
        stores = UserStores()
        stores.recover()
        assert not {"store", "store.open", "store.new", "store.old", "store.kpq.new"} & set(
            modes(folder)
        )
        count = stores.acquire(ALICE) / "count.txt"
        reached = int(count.read_text()) if count.exists() else 0
        assert least <= reached <= least + len(daemons)
        least = reached
        stores.release(ALICE)
        seal_now(stores)


def test_a_store_that_cannot_be_sealed_stays_open_and_is_logged_once(
    machine: Path, stores: UserStores, caplog: pytest.LogCaptureFixture
) -> None:
    """A store is not sealed to a key that is not its user's; the others are, held or not."""
    for user in (ALICE, BOB):
        write(stores.acquire(user) / "note.txt", user.encode())
    alice, bob = folder_of(machine, ALICE), folder_of(machine, BOB)
    own = (alice / "store.pub").read_bytes()
    shutil.copy(bob / "store.pub", alice / "store.pub")
    with caplog.at_level(logging.WARNING, logger="kiss.server.user_store"):
        stores.seal_all()
        stores.seal_idle()
        stores.seal_all()
    assert (alice / "store" / "note.txt").exists() and not (alice / "store.kpq").exists()
    assert sorted(modes(bob)) == SEALED
    logged = [r.getMessage() for r in caplog.records if r.name == "kiss.server.user_store"]
    assert logged == [
        f"The store in {alice} could not be sealed: "
        f"store.pub of {alice.name} is not the public key of its seed"
    ]
    assert stores.unsealed() == {
        ALICE: f"store.pub of {alice.name} is not the public key of its seed"
    }
    (alice / "store.pub").write_bytes(own)
    stores.seal_all()
    assert sorted(modes(alice)) == SEALED and stores.unsealed() == {}
    assert (stores.acquire(ALICE) / "note.txt").read_bytes() == ALICE.encode()


def test_the_owner_is_told_whose_store_could_not_be_sealed(machine: Path) -> None:
    """``unsealed`` lists a store until it is sealed, forgotten or opened anew.

    A store that a dead daemon left open is listed by its folder, and by
    its user's address once somebody asked for it by that.
    """
    alice, bob = (left_open_by_a_dead_daemon(user).parent for user in (ALICE, BOB))
    keys = {folder: (folder / "store.pub").read_bytes() for folder in (alice, bob)}
    (alice / "store.pub").write_bytes(keys[bob])
    (bob / "store.pub").write_bytes(keys[alice])
    stores = UserStores()
    assert stores.unsealed() == {}
    stores.recover()
    why = "store.pub of {} is not the public key of its seed"
    assert stores.unsealed() == {alice.name: why.format(alice.name), bob.name: why.format(bob.name)}
    stores.acquire(ALICE)
    stores.release(ALICE)
    assert stores.unsealed() == {ALICE: why.format(alice.name), bob.name: why.format(bob.name)}
    (alice / "store.pub").write_bytes(keys[alice])
    stores.seal_all()
    assert stores.unsealed() == {bob.name: why.format(bob.name)}
    stores.forget(BOB)
    assert stores.unsealed() == {}
    assert stores.acquire(BOB).is_dir() and stores.unsealed() == {}


@stopped_by_modes
@pytest.mark.parametrize("mode", [0o300, 0o400], ids=["not readable", "not searchable"])
def test_stores_that_cannot_be_looked_for_are_told_and_tried_again(
    machine: Path, caplog: pytest.LogCaptureFixture, mode: int
) -> None:
    """A ``users/`` that cannot be listed is not a machine without guests: the owner is told.

    The store a dead daemon left open stays as it is, ``unsealed`` and
    the log (once) say that no store could be looked for, and the next
    look, with the folder readable again, seals it.
    """
    store = left_open_by_a_dead_daemon(ALICE)
    users, stores = machine / "users", UserStores()
    users.chmod(mode)
    try:
        with caplog.at_level(logging.WARNING, logger="kiss.server.user_store"):
            stores.recover()
            stores.seal_idle()
        told = stores.unsealed()
    finally:
        users.chmod(0o700)
    why = f"the folder cannot be listed: {os.strerror(errno.EACCES)}"
    assert told == {"users/": why} and store.is_dir()
    logged = [r.getMessage() for r in caplog.records if r.name == "kiss.server.user_store"]
    assert logged == [f"No store in {users} could be sealed: {why}"]
    stores.recover()
    assert stores.unsealed() == {} and sorted(modes(store.parent)) == SEALED


def is_larger_than(path: Path, size: int) -> bool:
    """Return whether the file *path* is there and holds more than *size* bytes."""
    try:
        return path.stat().st_size > size
    except FileNotFoundError:
        return False


def empty_once_it_is_read(path: Path, archive: Path) -> None:
    """Empty the file *path* once a megabyte of it is in the *archive* that is being written."""
    if wait_for(functools.partial(is_larger_than, archive, 2**20)):
        os.truncate(path, 0)


def test_a_file_that_gets_shorter_while_it_is_sealed_is_not_sealed_as_it_is_not(
    machine: Path, stores: UserStores, caplog: pytest.LogCaptureFixture
) -> None:
    """Sealing fails rather than make up the end of a file that was cut while it was read.

    The store stays open and listed, the archive of before stays as it
    was, the half-written one is deleted, and the next try is an idle
    time later.  The file is 8 GiB of nothing: far more than is read
    before it is cut, so the cut always comes in time.
    """
    store = stores.acquire(ALICE)
    write(store / "note.txt", b"sealed before")
    stores.release(ALICE)
    seal_now(stores)
    folder = folder_of(machine, ALICE)
    archive = (folder / "store.kpq").read_bytes()
    stores.acquire(ALICE)
    with open(store / "cut.bin", "wb") as file:
        file.truncate(2**33)
    stores.release(ALICE)
    cutter = threading.Thread(
        target=empty_once_it_is_read, args=(store / "cut.bin", folder / "store.kpq.new")
    )
    cutter.start()
    with caplog.at_level(logging.WARNING, logger="kiss.server.user_store"):
        seal_now(stores)
    cutter.join()
    why = f"{store / 'cut.bin'} got shorter while it was read"
    logged = [r.getMessage() for r in caplog.records if r.name == "kiss.server.user_store"]
    assert logged == [f"The store in {folder} could not be sealed: {why}"]
    assert stores.unsealed() == {ALICE: why}
    assert (store / "note.txt").read_bytes() == b"sealed before"
    assert (folder / "store.kpq").read_bytes() == archive
    assert not (folder / "store.kpq.new").exists()
    stores.seal_idle()
    assert store.is_dir()
    seal_now(stores)
    assert sorted(modes(folder)) == SEALED and stores.unsealed() == {}
    assert snapshot(stores.acquire(ALICE)).keys() == {"note.txt", "cut.bin"}
    assert (store / "cut.bin").read_bytes() == b""


def test_a_sealed_store_is_a_signed_stream_that_holds_a_tar_archive(
    machine: Path, stores: UserStores
) -> None:
    """``store.kpq`` is what the module says, taken apart with ``pqc`` and ``tarfile`` alone."""
    store = stores.acquire(ALICE)
    write(store / "note.txt", b"sealed")
    write(store / "more" / "segments.bin", bytes(range(256)) * 1000)
    stores.release(ALICE)
    seal_now(stores)
    folder, keys = folder_of(machine, ALICE), machine / "keys"
    name = folder.name.encode()
    blob = (folder / "store.kpq").read_bytes()
    signature = blob[-4 - int.from_bytes(blob[-4:], "big") : -4]
    sealed = blob[: -4 - len(signature)]
    assert len(signature) == 4627 and len(sealed) > 4 * SEGMENT
    assert pqc.verify(
        (keys / "machine.sig.pub").read_bytes(),
        signed_message(sealed),
        signature,
        b"kiss-store-sig|" + name,
    )
    machine_key = pqc.SealKey(
        (keys / "machine.kem.pub").read_bytes(), (keys / "machine.kem").read_bytes()
    )
    seed = pqc.unseal(machine_key, (folder / "store.key").read_bytes(), b"kiss-store-key|" + name)
    user_key = pqc.SealKey((folder / "store.pub").read_bytes(), seed)
    archive = b"".join(pqc.unseal_stream(user_key, [sealed], b"kiss-store|" + name))
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        assert sorted(tar.getnames()) == ["more", "more/segments.bin", "note.txt"]
        note = tar.extractfile("note.txt")
        assert note is not None and note.read() == b"sealed"


def large_file(path: Path, size: int) -> None:
    """Make the file *path* of *size* bytes: zeros that take no room on disk, and three marks."""
    with open(path, "wb") as file:
        file.truncate(size)
        for mark, offset in enumerate((0, size // 2, size - 1), start=1):
            file.seek(offset)
            file.write(bytes([mark]))


@pytest.mark.parametrize(
    "size",
    [
        2**27,
        pytest.param(2**30, marks=pytest.mark.slow),
        pytest.param(2**31 + 2**20, marks=pytest.mark.slow),
    ],
    ids=["128MiB", "1GiB", "over2GiB"],
)
def test_a_store_of_any_size_is_sealed_and_opened_in_little_memory(
    stores: UserStores, tmp_path: Path, size: int, record_property: Callable[[str, object], None]
) -> None:
    """A file of 128 MiB, of 1 GiB, of more than 2 GiB comes back byte for byte.

    Neither sealing nor opening keeps the archive in memory: the Python
    objects of either stay under 16 MiB whatever the size.  The two large
    sizes are slow tests.
    """
    store = stores.acquire(ALICE)
    large_file(store / "large.bin", size)
    large_file(tmp_path / "same.bin", size)
    stores.release(ALICE)
    tracemalloc.start()
    try:
        started = time.perf_counter()
        seal_now(stores)
        sealed = time.perf_counter()
        seal_peak = tracemalloc.get_traced_memory()[1]
        archive_size = (store.parent / "store.kpq").stat().st_size
        tracemalloc.reset_peak()
        assert stores.acquire(ALICE) == store
        opened = time.perf_counter()
        open_peak = tracemalloc.get_traced_memory()[1]
        assert archive_size > size
        assert filecmp.cmp(store / "large.bin", tmp_path / "same.bin", shallow=False)
        assert max(seal_peak, open_peak) < MOST_MEMORY
    finally:
        tracemalloc.stop()
        stores.forget(ALICE)
    record_property("seal_seconds", round(sealed - started, 3))
    record_property("open_seconds", round(opened - sealed, 3))
    print(
        f"{size / 2**20:.0f} MiB store: sealed in {sealed - started:.3f}s "
        f"({seal_peak / 2**20:.1f} MiB), opened in {opened - sealed:.3f}s "
        f"({open_peak / 2**20:.1f} MiB)"
    )


def made_by_the_module() -> int:
    """Return the bytes of the objects that code of ``user_store`` and ``pqc`` made and still holds.

    What the libraries below them make is not counted: the reader of a
    named pipe gets its buffer when the pipe opens, which is just when
    :func:`kept_of_the_first_reading` looks.
    """
    files = (user_store.__file__, pqc.__file__)
    made_there = [tracemalloc.Filter(True, file) for file in files]
    snapshot = tracemalloc.take_snapshot().filter_traces(made_there)
    return sum(statistic.size for statistic in snapshot.statistics("filename"))


def kept_of_the_first_reading(machine: Path, stores: UserStores, size: int) -> int:
    """Return the bytes an opener of Alice's store holds when it has read the archive once.

    The store holds one file of *size* bytes.  The opener is looked at
    while it waits for the key (:func:`opener_at_the_key`): what it has
    made by then and still holds, it keeps for the second reading.  It
    gets the key then, and opens the store.
    """
    store = stores.acquire(ALICE)
    large_file(store / "large.bin", size)
    stores.release(ALICE)
    seal_now(stores)
    before = made_by_the_module()
    with opener_at_the_key(stores, folder_of(machine, ALICE)) as outcome:
        kept = made_by_the_module() - before
    assert outcome == [store] and (store / "large.bin").stat().st_size == size
    stores.release(ALICE)
    return kept


def test_what_an_opener_keeps_of_the_first_reading_does_not_grow_with_the_store(
    machine: Path, stores: UserStores
) -> None:
    """Between its two readings an opener holds no more for 128 MiB than for 1 MiB.

    It reads the archive a mebibyte at a time and has to know each piece
    again at the second reading.  What it keeps for that is not in
    memory, not even a pointer for each piece: a proof of each, 37 bytes
    and an object, would be 20 MiB for a store of 256 GiB.
    """
    tracemalloc.start()
    try:
        small = kept_of_the_first_reading(machine, stores, 2**20)
        large = kept_of_the_first_reading(machine, stores, 2**27)
    finally:
        tracemalloc.stop()
    more_pieces = (2**27 - 2**20) // 2**20
    assert large - small < 8 * more_pieces, (small, large)


def use_without_end(stores: UserStores, done: threading.Event) -> None:
    """Enter and leave Alice's store until *done* is set."""
    while not done.is_set():
        with stores.use(ALICE):
            pass


def use_until_stopped(
    stores: UserStores,
    opened: bool,
    started: threading.Event,
    stopped: threading.Event,
    done: threading.Event,
) -> None:
    """Enter and leave Alice's store without end; once the thread is stopped, wait for *done*.

    With *opened* the thread has used the store once before it sets
    *started*, so the stop comes while it enters and leaves an open store
    and not while it opens a sealed one.  The thread has dealt with its
    stop when it sets *stopped*, and lives on, as the thread of a task
    may: a block of it that still held the store would go on holding it.

    The loop is a function of its own.  CPython raises a stop that
    comes where a loop goes round outside the ``try`` blocks of the
    function the loop is in (always on 3.13, for some loops on 3.14):
    here it would end the thread before it says that it was stopped.
    And the thread has no trace function.  The tracer of ``coverage``
    runs code of its own in a thread it traces: a stop that comes there
    is dropped, or leaves the tracer's lock taken and every thread of
    the test run waiting for it.
    """
    sys.settrace(None)
    try:
        if opened:
            with stores.use(ALICE):
                pass
        started.set()
        use_without_end(stores, done)
    except KeyboardInterrupt:
        pass
    stopped.set()
    done.wait(30)


@contextmanager
def stopped_task(stores: UserStores, delay: float, opened: bool = False) -> Iterator[None]:
    """Run the block after a thread that used Alice's store was stopped, and before it ends.

    The thread enters and leaves the store as fast as it can and is
    stopped as the daemon stops a task, by ``KeyboardInterrupt`` raised
    in it, *delay* seconds after it set out (after its first use of the
    store with *opened*).  Threads take turns every microsecond meanwhile:
    otherwise the stop would only ever come where the thread waits for
    the disk, and not between any two steps of it.
    """
    started, stopped, done = threading.Event(), threading.Event(), threading.Event()
    task = threading.Thread(target=use_until_stopped, args=(stores, opened, started, stopped, done))
    task.start()
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        assert started.wait(30)
        time.sleep(delay)
        assert inject(task) == 1
        assert stopped.wait(30)
        yield
    finally:
        sys.setswitchinterval(interval)
        done.set()
        task.join()


def test_a_task_stopped_at_any_point_of_use_leaves_no_hold_behind(
    machine: Path, stores: UserStores
) -> None:
    """A thread is stopped while it opens its store, and while it enters and leaves it.

    Two hundred times, a little later each time, and every time the store
    is sealed right afterwards though the thread still lives: no block of
    it holds the store, wherever the stop came.
    """
    for content in (b"made", b"kept"):  # What the threads do has been done once before them.
        with stores.use(ALICE) as ctx:
            write(ctx.store / "note.txt", content)
        seal_now(stores)
    folder = folder_of(machine, ALICE)
    for step in range(STOPS):
        with stopped_task(stores, step * 20e-6, opened=bool(step % 2)):
            seal_now(stores)
            assert sorted(modes(folder)) == SEALED, f"stop {step} left the store held or open"
    assert (stores.acquire(ALICE) / "note.txt").read_bytes() == b"kept"


def test_a_stopped_task_does_not_give_away_a_store_that_is_in_use(stores: UserStores) -> None:
    """While a connection holds a store, tasks that use it are stopped at many points.

    A second daemon that seals whatever it can get never gets that store:
    a task that is stopped as it enters does not let go of what its daemon
    has open.
    """
    note = stores.acquire(ALICE) / "note.txt"
    with stores.use(ALICE):
        write(note, b"in use")
    done = threading.Event()
    rival = threading.Thread(target=seal_until, args=(UserStores(wait=0), done))
    rival.start()
    try:
        for step in range(STOPS):
            with stopped_task(stores, step * 5e-6):
                assert note.read_bytes() == b"in use", f"stop {step} gave the store away"
    finally:
        done.set()
        rival.join()


def enter_and_end(
    stores: UserStores, entered: list[AbstractContextManager[object]], leave: threading.Event
) -> None:
    """Enter a block that uses Alice's store, keep it in *entered* and end without leaving it."""
    block = stores.use(ALICE)
    block.__enter__()
    entered.append(block)
    leave.wait(30)


def test_a_block_whose_thread_has_ended_holds_the_store_no_longer(
    machine: Path, stores: UserStores
) -> None:
    """A block that was entered and never left holds the store only while it and its thread live.

    That is what a stop leaves behind when it comes just as a block is
    entered or left: a block that goes when the stop has been dealt with
    or, if something keeps it, when its thread ends.  Leaving it later,
    from elsewhere, changes nothing.
    """
    folder = folder_of(machine, ALICE)
    dropped = stores.use(ALICE)
    dropped.__enter__()
    seal_now(stores)
    assert (folder / "store").is_dir()
    del dropped
    seal_now(stores)
    assert sorted(modes(folder)) == SEALED
    entered: list[AbstractContextManager[object]] = []
    leave, context = threading.Event(), contextvars.copy_context()
    task = threading.Thread(target=context.run, args=(enter_and_end, stores, entered, leave))
    task.start()
    assert wait_for(functools.partial(bool, entered))
    seal_now(stores)
    assert (folder / "store").is_dir()
    leave.set()
    task.join()
    seal_now(stores)
    assert sorted(modes(folder)) == SEALED
    context.run(entered[0].__exit__, None, None, None)
    with stores.use(ALICE) as ctx:
        assert ctx.store.is_dir()
    seal_now(stores)
    assert sorted(modes(folder)) == SEALED


def is_sealed(folder: Path) -> bool:
    """Return whether the user folder *folder* holds a sealed store and no open one."""
    return (folder / "store.kpq").exists() and not (folder / "store").exists()


def test_the_sealer_thread_seals_what_nobody_holds(machine: Path, tmp_path: Path) -> None:
    """The thread seals a leftover when it starts, and one that appears later at its next look."""
    alice = left_open_by_a_dead_daemon(ALICE).parent
    stores = UserStores()
    stores.start()
    stores.start()
    try:
        assert wait_for(functools.partial(is_sealed, alice))
        write(tmp_path / "later" / "note.txt", b"left open later")
        (alice / "store.open").touch()
        os.rename(tmp_path / "later", alice / "store")
        assert wait_for(functools.partial(is_sealed, alice))
    finally:
        stores.stop()
        stores.stop()
    assert "user-stores" not in [thread.name for thread in threading.enumerate()]
    assert (stores.acquire(ALICE) / "note.txt").read_bytes() == b"left open later"


def ask_when_all_are_ready(stores: UserStores, barrier: threading.Barrier) -> str:
    """Return ``stores.available()``, asked at the moment every other asker asks."""
    barrier.wait(timeout=30)
    return stores.available()


def test_daemons_starting_together_agree_on_the_keys_of_the_machine(machine: Path) -> None:
    """Of several processes that find a machine without keys, one makes them for all."""
    daemons = [UserStores() for _ in range(8)]
    barrier = threading.Barrier(len(daemons))
    with ThreadPoolExecutor(len(daemons)) as pool:
        answers = list(pool.map(ask_when_all_are_ready, daemons, [barrier] * len(daemons)))
    assert answers == [""] * len(daemons)
    assert [path.name for path in machine.iterdir()] == ["keys"]
    write(daemons[0].acquire(ALICE) / "note.txt", b"sealed by the first")
    for sealer, opener in zip(daemons, daemons[1:]):
        sealer.release(ALICE)
        seal_now(sealer)
        assert (opener.acquire(ALICE) / "note.txt").read_bytes() == b"sealed by the first"


def test_a_machine_with_damaged_keys_keeps_no_stores(machine: Path, tmp_path: Path) -> None:
    """Keys that do not belong together or are not all there are refused, never replaced."""
    assert UserStores().available() == UserStores(tmp_path / "other").available() == ""
    keys = machine / "keys"
    for name in ("machine.kem.pub", "machine.sig.pub"):
        own = (keys / name).read_bytes()
        shutil.copy(tmp_path / "other" / "keys" / name, keys / name)
        stores = UserStores()
        assert stores.available() == f"keys/{name} is not the public key of its seed"
        with pytest.raises(pqc.Tampered):
            stores.acquire(ALICE)
        (keys / name).write_bytes(own)
    genuine = {name: (keys / name).read_bytes() for name in KEY_FILES}
    (keys / "machine.sig").unlink()
    missing = f"the keys of this machine cannot be read: {os.strerror(errno.ENOENT)}"
    assert UserStores().available() == missing
    (keys / "machine.sig").write_bytes(genuine["machine.sig"])
    (keys / "machine.kem").unlink()
    stores = UserStores()
    assert stores.available().startswith("the keys of this machine cannot be read: ")
    with pytest.raises(OSError):
        stores.acquire(ALICE)
    assert [path.name for path in machine.iterdir()] == ["keys"]
    del genuine["machine.kem"]
    assert {path.name: path.read_bytes() for path in keys.iterdir()} == genuine


def test_keys_that_other_accounts_can_reach_are_not_loaded(machine: Path, tmp_path: Path) -> None:
    """The key folder and each key file must be this account's alone and no link: else no stores."""
    assert UserStores().available() == ""
    keys = machine / "keys"
    refusal = "the keys of this machine cannot be read: {}"
    for path, opened in ((keys, 0o755), *((keys / name, 0o640) for name in KEY_FILES)):
        private = stat.S_IMODE(path.stat().st_mode)
        path.chmod(opened)
        stores = UserStores()
        why = f"{path} is open to other accounts (mode {opened:04o})"
        assert stores.available() == refusal.format(why)
        with pytest.raises(PermissionError, match=re.escape(why)):
            stores.acquire(ALICE)
        path.chmod(private)
    for path, kind in ((keys, "folder"), (keys / "machine.kem", "file")):
        os.rename(path, tmp_path / "moved")
        os.symlink(tmp_path / "moved", path)
        assert UserStores().available() == refusal.format(f"{path} is not a {kind} of this account")
        path.unlink()
        os.rename(tmp_path / "moved", path)
    assert [path.name for path in machine.iterdir()] == ["keys"]
    assert UserStores().available() == ""


def test_the_machine_home_is_this_accounts_alone(
    machine: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A home this module makes is private under any umask; one it finds is closed to the others.

    Whoever can add or rename what is in the machine home or in
    ``users/`` can put a folder of their own where the keys and the
    stores are looked for: neither is left to another account, and a
    ``users/`` that this account did not make as a folder is refused.
    """
    umask = os.umask(0)
    try:
        UserStores().acquire(ALICE)
    finally:
        os.umask(umask)
    assert [path for path in (machine, *machine.rglob("*")) if path.lstat().st_mode & 0o077] == []
    found = tmp_path / "found"
    (found / "users").mkdir(parents=True)
    found.chmod(0o777)
    (found / "users").chmod(0o755)
    with caplog.at_level(logging.WARNING, logger="kiss.server.user_store"):
        assert UserStores(found).acquire(ALICE).is_dir()
    assert modes(tmp_path)["found"] == 0o755 and modes(found)["users"] == 0o700
    assert [r.getMessage() for r in caplog.records if r.name == "kiss.server.user_store"] == [
        f"{found} was open to other accounts (mode 0777): it is mode 0755 now",
        f"{found / 'users'} was open to other accounts (mode 0755): it is mode 0700 now",
    ]
    planted = tmp_path / "planted"
    assert UserStores(planted).available() == ""
    os.symlink(found / "users", planted / "users")
    with pytest.raises(PermissionError, match="users is not a folder of this account"):
        UserStores(planted).acquire(ALICE)


@stopped_by_modes
def test_new_keys_are_used_only_once_their_name_is_on_disk(machine: Path) -> None:
    """Keys whose folder could not be put on disk are refused, not taken for another daemon's.

    A machine home that cannot be opened for reading takes the new
    ``keys/`` but cannot be asked to put that name on disk.
    """
    machine.mkdir(mode=0o300)
    try:
        refused = [UserStores().available() for _ in range(2)]
    finally:
        machine.chmod(0o700)
    why = f"the keys of this machine cannot be read: {os.strerror(errno.EACCES)}"
    assert refused == [why, why]
    assert UserStores().available() == ""


@stopped_by_modes
def test_a_new_store_is_made_only_where_its_name_is_put_on_disk(
    machine: Path, stores: UserStores
) -> None:
    """``users/`` and a user's folder are put on disk when they are made, or no store is opened.

    The folder each is made in cannot be opened for reading here, so
    it takes the new name but cannot be asked to put it on disk.
    """
    assert stores.available() == ""
    for unsynced, user in ((machine, ALICE), (machine / "users", BOB)):
        unsynced.chmod(0o300)
        try:
            with pytest.raises(PermissionError):
                stores.acquire(user)
        finally:
            unsynced.chmod(0o700)
        assert stores.acquire(user).is_dir()


def test_what_lies_where_a_file_is_staged_is_neither_written_nor_kept(
    machine: Path, stores: UserStores, tmp_path: Path
) -> None:
    """A file or a link planted under a staging name gets no key, and gives its mode to none."""
    assert stores.available() == ""
    folder = folder_of(machine, ALICE)
    for made in (folder.parent, folder):
        made.mkdir(mode=0o700)
    write(folder / "store.pub.new", b"planted", 0o644)
    os.symlink(tmp_path / "captured", folder / "store.key.new")
    stores.acquire(ALICE)
    assert (modes(folder)["store.pub"], modes(folder)["store.key"]) == (0o600, 0o600)
    assert (folder / "store.key").is_file() and not (folder / "store.key").is_symlink()
    assert not (tmp_path / "captured").exists()
    # A lock file is not opened through a link either.
    os.symlink(tmp_path / "captured", machine / "users" / f"{user_store.slug(BOB)}.lock")
    with pytest.raises(OSError, match=os.strerror(errno.ELOOP)):
        stores.acquire(BOB)
    assert not (tmp_path / "captured").exists()


def test_forget_deletes_everything_of_a_user(machine: Path, stores: UserStores) -> None:
    """The store, sealed or open, the keys and the home are gone; the address starts anew."""
    for user in (ALICE, BOB):
        write(stores.acquire(user) / "note.txt", user.encode())
        write(stores.context(user).home / "work" / "result.txt", user.encode())
        stores.release(user)
    seal_now(stores)
    stores.acquire(BOB)
    stores.forget(ALICE)
    stores.forget(BOB)
    stores.forget("nobody@example.com")
    assert list((machine / "users").iterdir()) == []
    assert list(stores.acquire(ALICE).iterdir()) == []


def test_default_is_the_one_instance_of_the_machine_home(
    machine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every caller in a process shares the stores of its machine home."""
    stores = user_store.default()
    assert user_store.default() is stores
    assert stores.acquire(ALICE) == folder_of(machine, ALICE) / "store"
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "another"))
    assert user_store.default() is not stores
    assert (
        user_store.default().context(ALICE).store
        == folder_of(tmp_path / "another", ALICE) / "store"
    )


def count(stores: UserStores, user: str, name: str, rounds: int) -> None:
    """Count to *rounds* in the file *name* of *user*'s store, holding the store for each step."""
    for step in range(rounds):
        with stores.use(user) as ctx:
            counter = ctx.store / name
            assert (int(counter.read_text()) if counter.exists() else 0) == step
            counter.write_text(str(step + 1))


def seal_until(stores: UserStores, done: threading.Event) -> None:
    """Seal whatever nobody holds, again and again, until *done* is set."""
    while not done.is_set():
        seal_now(stores)


def test_threads_that_use_and_seal_stores_at_once_lose_nothing(stores: UserStores) -> None:
    """Two users, two threads each and a sealer that seals at every chance: every write is kept."""
    rounds, done = 25, threading.Event()
    sealer = threading.Thread(target=seal_until, args=(stores, done))
    sealer.start()
    try:
        with ThreadPoolExecutor(4) as pool:
            jobs = [
                pool.submit(count, stores, user, name, rounds)
                for user in (ALICE, BOB)
                for name in ("first.txt", "second.txt")
            ]
            for job in jobs:
                job.result()
    finally:
        done.set()
        sealer.join()
    seal_now(stores)
    for user in (ALICE, BOB):
        assert snapshot(stores.acquire(user)).keys() == {"first.txt", "second.txt"}
        for name in ("first.txt", "second.txt"):
            assert (stores.context(user).store / name).read_text() == str(rounds)


def test_a_store_of_fifty_megabytes_seals_and_opens_in_seconds(
    stores: UserStores, record_property: Callable[[str, object], None]
) -> None:
    """50 files of 1 MiB that do not compress: sealed and opened, each well within a bound."""
    store = stores.acquire(ALICE)
    block = os.urandom(1024 * 1024)
    for index in range(50):
        (store / f"{index:02}.bin").write_bytes(block[index:] + block[:index])
    stores.release(ALICE)
    started = time.perf_counter()
    seal_now(stores)
    sealed = time.perf_counter()
    assert stores.acquire(ALICE) == store
    opened = time.perf_counter()
    assert len(list(store.iterdir())) == 50
    assert (store / "49.bin").read_bytes() == block[49:] + block[:49]
    record_property("seal_seconds", round(sealed - started, 3))
    record_property("open_seconds", round(opened - sealed, 3))
    print(f"50 MB store: sealed in {sealed - started:.3f}s, opened in {opened - sealed:.3f}s")
    assert sealed - started < MOST_SECONDS and opened - sealed < MOST_SECONDS
