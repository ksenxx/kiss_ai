# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: this machine's signing key, on real files with real cryptography.

:func:`kiss.core.machine_keys.machine_sign_key` is what code below the
server layer loads the key with.  How the keys are made, read and
refused is tested through the sealed stores, which read them with the
same loader (``src/kiss/tests/server/test_user_store.py``, where the
cases that cannot occur on these machines are listed).  Here is the
entry point itself: it returns the pair of ``$KISS_HOME``, made once,
and raises what the loader raises.  ``pqc.Unavailable`` has no test:
the installed ``cryptography`` has the post-quantum algorithms.

:func:`kiss.core.machine_keys.user_key`, the pair of a guest, is read by
those stores and by the key store
(``src/kiss/tests/core/test_key_store.py``) as well; here is what it
promises by itself.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import cast

import pytest

from kiss.core import pqc
from kiss.core.machine_keys import machine_keys, machine_sign_key, user_key
from kiss.tests.conftest import posix_only

KEY_FILES = ["machine.kem", "machine.kem.pub", "machine.sig", "machine.sig.pub"]
"""What ``keys/`` of a machine home holds."""


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``KISS_HOME`` at a machine home of the test's own, not made yet, and return it."""
    home = tmp_path / "machine"
    monkeypatch.setenv("KISS_HOME", str(home))
    return home


def test_the_signing_key_is_the_one_of_the_machine_home_made_once(machine: Path) -> None:
    """A home without keys gets both pairs; every later call reads the same pair, which signs."""
    key = machine_sign_key()
    keys = machine / "keys"
    assert sorted(path.name for path in keys.iterdir()) == KEY_FILES
    assert key.public == (keys / "machine.sig.pub").read_bytes()
    assert key.seed == (keys / "machine.sig").read_bytes()
    assert pqc.verify(key.public, b"hello", pqc.sign(key, b"hello", b"test"), b"test")
    assert machine_sign_key() == key


@posix_only("who else may reach a key is told by file modes")
def test_a_key_that_cannot_be_trusted_is_not_returned(machine: Path) -> None:
    """Keys are private; one open to others, of another seed or missing is told, not returned."""
    own = machine_sign_key()
    assert [path for path in (machine, *machine.rglob("*")) if path.lstat().st_mode & 0o077] == []
    public = machine / "keys" / "machine.sig.pub"
    public.chmod(0o640)
    with pytest.raises(PermissionError, match="machine.sig.pub is open to other accounts"):
        machine_sign_key()
    public.chmod(0o600)
    public.write_bytes(pqc.new_sign_key().public)
    with pytest.raises(pqc.Tampered, match="machine.sig.pub is not the public key of its seed"):
        machine_sign_key()
    public.write_bytes(own.public)
    public.rename(machine / "moved")
    with pytest.raises(FileNotFoundError):
        machine_sign_key()
    (machine / "moved").rename(public)
    assert machine_sign_key() == own


def test_a_guests_key_pair_is_made_once_and_is_good_in_its_folder_only(machine: Path) -> None:
    """A folder without a key gets a pair, its seed sealed for that folder; every later call
    reads the same pair.  Another folder does not open it, and a folder that has a sealed
    store and no key gets no new pair, which would not open that store."""
    keys = machine_keys(machine / "keys")
    alice, bob, carol = (machine / "users" / name for name in ("alice", "bob", "carol"))
    for folder in (alice, bob, carol):
        folder.mkdir(parents=True)
    key = user_key(alice, keys)
    assert sorted(path.name for path in alice.iterdir()) == ["store.key", "store.pub"]
    assert key.public == (alice / "store.pub").read_bytes()
    assert cast(bytes, key.seed) not in (alice / "store.key").read_bytes()
    assert pqc.unseal(key, pqc.seal(key.public, b"hello", b"test"), b"test") == b"hello"
    assert user_key(alice, keys) == key
    for name in ("store.key", "store.pub"):
        shutil.copy(alice / name, bob / name)
    with pytest.raises(pqc.Tampered):
        user_key(bob, keys)
    (carol / "store.kpq").write_bytes(b"a sealed store")
    with pytest.raises(FileNotFoundError):
        user_key(carol, keys)
    assert sorted(path.name for path in carol.iterdir()) == ["store.kpq"]
