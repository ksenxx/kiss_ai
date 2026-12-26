# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a reader of the machine keys that their renewal overtakes gets the keys of one folder.

``machine_keys`` reads four files of ``keys/``, and
``src/kiss/scripts/renew_machine_keys.py`` moves that folder away and
another into its place (review of audit P186-2).  A reader that was
between the sealing pair and the signing pair then took the first of
the keys that were and the second of the new ones, and the key store
it sealed with them opened with no keys of the machine.

Reader, script, keys and store are the real ones.  A hook on what the
interpreter is about to do (``sys.addaudithook``) puts the renewal
where no timing from outside could: at the reader's first open of the
signing key (as ``test_renew_machine_keys.py`` cuts and holds the
script).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from kiss.core import key_store
from kiss.core.machine_keys import keys_lock
from kiss.tests.conftest import posix_only, source_pinned_env, wait_for
from kiss.tests.scripts.test_renew_machine_keys import (  # noqa: F401 - home is the fixture
    BLOCKED,
    HELD,
    home,
    is_waiting,
    public,
    running,
)

pytestmark = posix_only("./rsorcar runs the renewal on a POSIX remote")

BEFORE, AFTER = "export OPENAI_API_KEY=sk-before-51c2\n", "export OPENAI_API_KEY=sk-after-8d7e\n"
"""The text of the key store before the reader's write, and the text it writes."""

READS = """
from kiss.core import key_store
from kiss.core.config import machine_home


def overtake(seen, args):
    if seen == "open" and not begun and str(args[0]).endswith("keys/machine.sig.pub"):
        begun.append(True)
        renew()


begun = []
sys.addaudithook(overtake)
key_store.write(machine_home(), sys.argv[1])
"""
"""The end of a program that seals its first argument as the key store of its machine home, and
calls ``renew()`` when it opens the signing key for the first time: the sealing pair is read."""

RENEWED = """
import subprocess, sys


def renew():
    script = [sys.executable, "-m", "kiss.scripts.renew_machine_keys", "renew"]
    subprocess.run(script, check=True, timeout=120, stdout=subprocess.DEVNULL)

""" + READS
"""A reader (:data:`READS`) during whose reading the script renews the keys, from start to end."""

MOVED = BLOCKED + """
import subprocess, time

held, reached, go = sys.argv[3:6]


def renew():
    script = subprocess.Popen([sys.executable, "-c", held, "keys", reached, go, "renew"])
    while not os.path.exists(reached):
        if script.poll() is not None:
            os._exit(7)
        time.sleep(0.01)

""" + READS.replace("sys.argv[1]", "sys.argv[6]")
"""A reader (:data:`READS`, the text is its sixth argument) during whose reading the script
(the program that is the third argument, held as ``HELD`` is) has moved the keys away and is
about to put the new ones in their place; it tells as ``BLOCKED`` does.  A script that ends
before it got there ends the reader, with status 7."""

MOVED_AT_THE_LOOK = MOVED.replace(
    'str(args[0]).endswith("keys/machine.sig.pub")', "str(args[0]) == str(machine_home())"
)
"""As :data:`MOVED`, one step earlier: the reader has found that the home has keys and opens the
home to put its names on disk, before it looks at the folder of the keys."""


def test_a_reader_the_renewal_overtakes_seals_with_the_keys_that_are_in_place(
    home: Path,  # noqa: F811
) -> None:
    """The store the reader sealed opens with the machine's keys, which are the new ones."""
    key_store.write(home, BEFORE)
    old = public(home)
    done = subprocess.run(
        [sys.executable, "-c", RENEWED, AFTER], env=source_pinned_env(), timeout=300
    )
    assert done.returncode == 0
    assert public(home) != old, "the keys were not renewed under the reader"
    assert key_store.read(home) == AFTER


@pytest.mark.parametrize("reads", [MOVED, MOVED_AT_THE_LOOK], ids=["reading", "looking"])
def test_a_reader_whose_keys_are_moved_away_waits_for_the_new_ones(
    home: Path,  # noqa: F811
    tmp_path: Path,
    reads: str,
) -> None:
    """Between the script's two renames the home has no keys: the reader, which found them a
    moment before (it was reading them, or about to look at their folder), waits for the
    script as one that finds none does, and seals with its keys."""
    key_store.write(home, BEFORE)
    old = public(home)
    reached, waiting, go = (tmp_path / name for name in ("reached", "waiting", "go"))
    lock = keys_lock(home / "keys")
    with running(reads, lock, waiting, HELD, reached, go, AFTER) as reader:
        try:
            assert is_waiting(reader, waiting), "the reader did not wait for the keys"
            assert reached.exists() and not (home / "keys").exists()
        finally:
            go.touch()  # the script goes on, whatever became of the reader
        assert reader.wait(120) == 0
    assert wait_for((home / "keys.host").exists, 120), "the renewal did not end"
    assert public(home) != old
    assert key_store.read(home) == AFTER
