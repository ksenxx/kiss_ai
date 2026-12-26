# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a key store that is written or read while the machine's keys are renewed.

``src/kiss/scripts/renew_machine_keys.py`` carries the key store over to
new keys and then moves the folder of the keys away and the new one into
its place, all under the lock of the keys (rest of audit P186-2).  A
process that saved keys meanwhile sealed them to the keys that were
being replaced, a process that read the store between the carrying over
and the second rename could not open it, and a guest's store was taken
for a machine home of its own while the machine had no keys in place.

Script, keys, stores and processes are the real ones.  The script is
held or cut short where no timing from outside could do it, by a hook
on what the interpreter is about to do (``HELD`` and ``CUT`` of
``test_renew_machine_keys.py``), and a process says that it found the
lock of the keys held (``BLOCKED``).
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kiss.core import key_store
from kiss.core.machine_keys import holding_keys, keys_lock
from kiss.scripts import renew_machine_keys
from kiss.tests.conftest import posix_only, source_pinned_env, wait_for
from kiss.tests.scripts.test_renew_machine_keys import (  # noqa: F401 - home is the fixture
    BLOCKED,
    CUT,
    HELD,
    STAGED,
    home,
    is_waiting,
    public,
    running,
)

pytestmark = posix_only("./rsorcar runs the renewal on a POSIX remote")

BEFORE, AFTER = "export OPENAI_API_KEY=sk-before-7a1c\n", "export OPENAI_API_KEY=sk-after-e94b\n"
"""The text of a key store before a save, and the text that the save writes."""

SAVES = BLOCKED + """
from pathlib import Path

from kiss.core import key_store

key_store.write(Path(sys.argv[3]), sys.argv[4])
"""
"""A program that seals its fourth argument as the key store of the home that is its third,
and tells as ``BLOCKED`` does."""

READS = BLOCKED + """
from pathlib import Path

from kiss.core import key_store

print(key_store.read(Path(sys.argv[3])), end="")
"""
"""A program that prints the text of the key store of the home that is its third argument, as
the daemon reads it, and tells as ``BLOCKED`` does."""

EXPORTS = BLOCKED + """
from kiss.core import key_store

sys.argv[1:] = ["export", "--sealed", "--home", sys.argv[3]]
key_store.main()
"""
"""A program that prints the sealed keys of the home that is its third argument, as the loader
in ``api_keys.env`` has ``kiss-keys`` print them for a shell, and tells as ``BLOCKED`` does."""

OVERTAKEN = """
import os, subprocess, sys
from pathlib import Path

from kiss.core import key_store

begun = []


def overtake(frame, event, result):
    if event == "return" and frame.f_code.co_name == "machine_keys" and not begun:
        begun.append(True)
        renewal = subprocess.run([sys.executable, "-c", sys.argv[1], "keys.replaced-*", "renew"])
        if renewal.returncode != 9:
            os._exit(7)


sys.setprofile(overtake)
key_store.write(Path(sys.argv[2]), sys.argv[3])
"""
"""A program that seals its third argument as the key store of the home that is its second, and
is overtaken once it has the machine's keys (``machine_keys`` returns them): a renewal (the
program that is the first argument, ``CUT``) moves the keys away and ends there, as a killed
process does.  A renewal that ended otherwise ends the program, with status 7."""


def test_a_save_during_the_renewal_is_sealed_to_the_new_keys(
    home: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    """The renewal is about to put the carried-over store in place, the old keys are still
    the machine's: a save that sealed to them then left a store that no key in place opened,
    and deleted the file the renewal had staged."""
    key_store.write(home, BEFORE)
    old = public(home)
    reached, waiting, go = (tmp_path / name for name in ("reached", "waiting", "go"))
    with running(HELD, key_store.SEALED_FILE, reached, go, "renew") as renewal:
        assert wait_for(reached.exists, 120) and public(home) == old
        with running(SAVES, keys_lock(home / "keys"), waiting, home, AFTER) as save:
            try:
                assert is_waiting(save, waiting), "the save did not wait for the renewal"
            finally:
                go.touch()  # the renewal goes on, whatever became of the save
            assert renewal.wait(120) == 0
            assert save.wait(120) == 0
    assert public(home) != old
    assert key_store.read(home) == AFTER


def test_a_save_that_a_renewal_cut_short_overtakes_is_sealed_to_keys_the_home_has(
    home: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The save has read the keys, and a renewal moves them away and is killed before the new
    ones are in place: the file sealed to them opened with no keys the home has or gets.  The
    save seals again with the keys the home gets, and the next renewal carries that over."""
    key_store.write(home, BEFORE)
    old = public(home)
    save = [sys.executable, "-c", OVERTAKEN, CUT, str(home), AFTER]
    assert subprocess.run(save, env=source_pinned_env(), timeout=300).returncode == 0
    assert (home / STAGED).exists(), "the renewal was not cut short"
    assert public(home) != old and key_store.read(home) == AFTER
    assert renew_machine_keys.main([]) == 0
    assert "cut short" in capsys.readouterr().out and not (home / STAGED).exists()
    assert key_store.read(home) == AFTER


def test_a_reader_during_the_renewal_waits_for_the_new_keys(
    home: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    """Between the two renames the store is sealed to the new keys and the home has none in
    place: the daemon's reading and the program a shell runs failed with 'the key it is
    sealed to is not there'.  Both wait for the renewal and print the text."""
    key_store.write(home, BEFORE)
    reached, go = tmp_path / "reached", tmp_path / "go"
    lock = keys_lock(home / "keys")
    with running(HELD, "keys", reached, go, "renew") as renewal:
        assert wait_for(reached.exists, 120) and not (home / "keys").exists()
        waits = [tmp_path / "reads", tmp_path / "exports"]
        with running(READS, lock, waits[0], home) as reads:
            with running(EXPORTS, lock, waits[1], home) as exports:
                try:
                    assert is_waiting(reads, waits[0]), "the reader did not wait"
                    assert is_waiting(exports, waits[1]), "kiss-keys did not wait"
                finally:
                    go.touch()
                assert renewal.wait(120) == 0
                printed = [child.communicate(timeout=120)[0] for child in (reads, exports)]
                assert (reads.returncode, exports.returncode) == (0, 0)
    assert printed == [BEFORE, BEFORE]


def test_a_guests_store_stays_the_guests_while_the_keys_of_its_machine_are_away(
    home: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    """``users/<slug>/store`` of a machine home is a guest's store, sealed to the guest's key.

    The machine's keys told that it is one, and between the two renames of their renewal
    they are away: a save in the store then made keys inside it, as in a machine home of its
    own, and sealed to those what the machine's keys never opened again.  The test moves
    the keys away and back as the renewal does, under the lock of the keys.
    """
    store = home / "users" / "guest" / "store"
    store.mkdir(parents=True)
    key_store.write(home, BEFORE)  # the machine has keys: the folder is a guest's store
    key_store.write(store, BEFORE)
    keys, away, waiting = home / "keys", home / "keys.replaced-test", tmp_path / "waiting"
    with contextlib.ExitStack() as reaped:
        with holding_keys(keys):
            os.rename(keys, away)
            save = reaped.enter_context(running(SAVES, keys_lock(keys), waiting, store, AFTER))
            try:
                assert is_waiting(save, waiting), "the save did not wait for the machine's keys"
            finally:
                os.rename(away, keys)
        assert save.wait(120) == 0
    assert not (store / "keys").exists() and not (store / "bin").exists()
    assert key_store.read(store) == AFTER and key_store.read(home) == BEFORE
