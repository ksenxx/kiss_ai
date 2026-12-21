# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``src/kiss/scripts/renew_machine_keys.py``.

``main`` runs on a machine home of the test's own (``$KISS_HOME``), with
real keys and a really sealed key store, as ``./rsorcar`` runs it on a
remote.  The host is the one the tests run on: a home whose
``keys.host`` names any other names another host.  The stores of guests
follow the keys in ``singularity/tests/server/test_user_store.py``, and
the script inside the remote half of a deploy in
``scripts/test_rsorcar_remote_restart.sh``.

A machine that cannot make the keys (``pqc.Unavailable``) is not one
these tests run on.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from kiss.agents.sorcar import machine_channel, machines
from kiss.core import key_store
from kiss.core.machine_keys import machine_keys
from kiss.scripts import renew_machine_keys
from kiss.tests.conftest import posix_only

pytestmark = posix_only("./rsorcar runs the script on a POSIX remote")

TEXT = "export OPENAI_API_KEY=sk-marker-51c2d8\n"
"""The text of the key store of the home."""
HOST = socket.gethostname().split(".")[0].lower()
"""What a home names when its keys are this host's."""
ASKED = "the deploy asked for new ones"
"""Why the keys of a home are renewed when the script is told ``renew``."""
SEALED, STAMP, STAGED = key_store.SEALED_FILE, renew_machine_keys.HOST_FILE, "keys.renewed"

CUT = """
import fnmatch, os, sys

renamed = []


def cut(event, args):
    if renamed:
        os._exit(9)
    if event == "os.rename" and fnmatch.fnmatch(os.path.basename(os.fspath(args[1])), sys.argv[1]):
        renamed.append(args[1])


sys.addaudithook(cut)
from kiss.scripts import renew_machine_keys

sys.exit(renew_machine_keys.main(sys.argv[2:]))
"""
"""A program that runs the script with its arguments but the first, and ends as a killed process
does at the first thing it does after it has renamed something to a name that matches the first."""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return ``$KISS_HOME``: an empty machine home of the test's own."""
    home = tmp_path / "home" / ".kiss"
    home.mkdir(parents=True, mode=0o700)
    monkeypatch.setenv("KISS_HOME", str(home))
    return home


def run(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, str, str]:
    """Run the script with *arguments*; return its exit status and what it printed."""
    status = renew_machine_keys.main(list(arguments))
    printed = capsys.readouterr()
    return status, printed.out, printed.err


def public(home: Path, folder: str = "keys") -> bytes:
    """Return the public signing key in *folder* of *home*."""
    return machine_keys(home / folder, make=False).sign.public


def fingerprint(key: bytes) -> str:
    """Return the fingerprint of the public signing key *key* as the list of machines shows it."""
    return machines.key_fingerprint(machine_channel.encoded(key))


def cut_after(renamed: str, *arguments: str) -> int:
    """Run the script with *arguments* in a process that is cut off; return its exit status.

    The process ends, with status 9, at the first thing it does after
    it has renamed a file or folder to a name that matches *renamed*.
    A kill from outside cannot be timed to fall between two renames; a
    hook on what the interpreter is about to do (``sys.addaudithook``)
    can, and the script, the files and the renames are the real ones.
    """
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)}
    done = subprocess.run([sys.executable, "-c", CUT, renamed, *arguments], env=env, timeout=120)
    return done.returncode


def key_folders(home: Path) -> list[str]:
    """Return the names in *home* that start with ``keys``, sorted."""
    return sorted(path.name for path in home.glob("keys*"))


def test_keys_that_are_the_hosts_own_stay(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A home keeps keys that are its host's, and names the host from then on.

    A home without keys gets none made, whatever it is told.  One with
    keys keeps them when it names no host yet (its first deploy), names
    nothing, names this host as a person writes it, or names another and
    the user says ``keep``; with the daemon running as well.
    """
    stamp = home / STAMP
    assert run(capsys, "renew") == (0, "", "")
    assert key_folders(home) == [STAMP] and stamp.read_text() == HOST + "\n"
    key_store.write(home, TEXT)
    own = public(home)
    for recorded, arguments in (
        (None, []),
        ("", ["--running"]),
        (HOST.upper() + ".example.com\n", []),
        ("other-host\n", ["keep"]),
        ("other-host\n", ["--running", "keep"]),
    ):
        stamp.unlink()
        if recorded is not None:
            stamp.write_text(recorded)
        assert run(capsys, *arguments) == (0, "", "")
        assert stamp.read_text() == HOST + "\n" and public(home) == own
    assert key_folders(home) == ["keys", STAMP] and key_store.read(home) == TEXT


def test_a_copied_home_gets_keys_of_its_own(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A home that names another host gets new keys when the deploy says that it is a copy.

    Told nothing, the script leaves it as it is and says how to tell
    it: the host may have been given another name.  Told to renew, it
    waits for a daemon that is left running, and says so.  The renewal
    tells both fingerprints, keeps the old keys beside the new, lets
    what they sealed open, and names this host, so that the next run
    finds nothing to do.  A second renewal at once keeps the keys of
    both in folders of their own.
    """
    key_store.write(home, TEXT)
    old, stamp = machine_keys(home / "keys", make=False), home / STAMP
    stamp.write_text("Other-Host.example.com\n")
    of_another_host = (
        f"WARNING: the machine keys of this host are those of the host other-host ({STAMP} in"
        f" {home} says so) and stay as they are. Deploy with SORCAR_RENEW_KEYS=1 if this host"
        " was made from a copy of that host's disk (it gets keys of its own), or with"
        " SORCAR_RENEW_KEYS=0 if it is that host under a new name (it keeps them).\n"
    )
    assert run(capsys) == (0, of_another_host, "")
    assert run(capsys, "--running") == (0, of_another_host, "")
    assert run(capsys, "--running", "renew") == (
        0,
        "WARNING: the machine keys of this host are not replaced while kiss-web is running"
        f" ({ASKED}): deploy again, the same way, when it can be restarted.\n",
        "",
    )
    assert stamp.read_text() == "Other-Host.example.com\n" and public(home) == old.sign.public
    assert key_folders(home) == ["keys", STAMP]
    status, out, err = run(capsys, "renew")
    new = machine_keys(home / "keys", make=False)
    (kept,) = home.glob("keys.replaced-*")
    assert (status, err) == (0, "")
    assert out.splitlines()[:2] == [
        f"The machine keys of this host were replaced by new ones: {ASKED}.",
        f"The new keys have the fingerprint {fingerprint(new.sign.public)}; the ones it had"
        f" ({fingerprint(old.sign.public)}) are kept in {kept}: delete that folder once nothing"
        " is missing here.",
    ]
    assert len(out.splitlines()) == 3 and "/kssync on such a machine registers this host" in out
    assert new.sign.public != old.sign.public == public(home, kept.name)
    assert key_store.read(home) == TEXT and stamp.read_text() == HOST + "\n"
    assert key_folders(home) == ["keys", STAMP, kept.name]
    assert run(capsys) == (0, "", "") and public(home) == new.sign.public
    status, out, err = run(capsys, "renew")
    assert (status, err) == (0, "") and len(list(home.glob("keys.replaced-*"))) == 2
    assert public(home) != new.sign.public and key_store.read(home) == TEXT


def test_a_renewal_that_was_cut_short_is_finished_whatever_the_home_names(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The keys an earlier try made (``keys.renewed``) take their place at the next run.

    New keys in a home that has nothing else take their place.  A try
    that carried the key store over and ended before the keys changed
    place: the store does not open until this run has put them there,
    and it is not sealed a second time.  The home names this host and
    the run is told to keep the keys: neither leaves half a renewal
    behind.
    """
    cut = "an earlier renewal was cut short"
    finished = f"The machine keys of this host were replaced by new ones: {cut}."
    first = machine_keys(home / STAGED)
    status, out, err = run(capsys)
    assert (status, err) == (0, "") and key_folders(home) == ["keys", STAMP]
    assert out.splitlines()[:2] == [
        finished,
        f"The new keys have the fingerprint {fingerprint(first.sign.public)}; it had none before.",
    ]
    key_store.write(home, TEXT)
    staged = machine_keys(home / STAGED)
    assert public(home) == first.sign.public and key_store.renew(home, first, staged) == ""
    carried = (home / SEALED).read_bytes()
    with pytest.raises(OSError, match="it is not what this machine signed for this home"):
        key_store.read(home)
    status, out, err = run(capsys, "--running", "keep")
    assert (status, err) == (0, "") and f"({cut})" in out and public(home) == first.sign.public
    status, out, err = run(capsys, "keep")
    assert (status, err) == (0, "") and out.splitlines()[0] == finished
    assert public(home) == staged.sign.public and (home / SEALED).read_bytes() == carried
    assert key_store.read(home) == TEXT


def test_a_renewal_cut_while_the_keys_change_place_is_finished_or_complete(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A renewal that ends between its two renames, or right after them, leaves nothing wrong.

    Between them the home has no keys in place and still names the
    other host: the next run, told nothing, puts the new ones there and
    tells of the old ones in the folder that renewal gave them, not of
    a file with such a name.  Right after them the home has the new
    keys and names no host, never the other one, and the next run takes
    it for this host's.
    """
    key_store.write(home, TEXT)
    old, stamp = public(home), home / STAMP
    stamp.write_text("other-host\n")
    (home / "keys.replaced-notes.txt").write_text("not a folder of keys\n")
    assert cut_after("keys.replaced-*", "renew") == 9
    (kept,) = home.glob("keys.replaced-2*")
    made = public(home, STAGED)
    assert not (home / "keys").exists() and stamp.read_text() == "other-host\n"
    status, out, err = run(capsys)
    assert (status, err) == (0, "")
    assert out.splitlines()[:2] == [
        "The machine keys of this host were replaced by new ones: an earlier renewal was cut"
        " short.",
        f"The new keys have the fingerprint {fingerprint(made)}; the ones it had"
        f" ({fingerprint(old)}) are kept in {kept}: delete that folder once nothing is missing"
        " here.",
    ]
    assert public(home) == made and old == public(home, kept.name)
    assert key_store.read(home) == TEXT and stamp.read_text() == HOST + "\n"
    stamp.write_text("other-host\n")
    assert cut_after("keys", "renew") == 9
    assert not stamp.exists() and STAGED not in key_folders(home)
    assert public(home) != made and key_store.read(home) == TEXT
    assert run(capsys) == (0, "", "") and stamp.read_text() == HOST + "\n"


def test_what_the_old_keys_did_not_seal_is_named_and_left(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A key store that the keys of the home did not sign stays as it is, and the output says so."""
    key_store.write(home, TEXT)
    (home / SEALED).write_bytes(b"not what this machine sealed")
    status, out, err = run(capsys, "renew")
    assert (status, err) == (0, "")
    assert out.splitlines()[::2] == [
        f"The machine keys of this host were replaced by new ones: {ASKED}.",
        f"NOT carried over to the new keys: {home / SEALED}:"
        " the keys that are replaced did not sign it",
    ]
    assert (home / SEALED).read_bytes() == b"not what this machine sealed"


def test_keys_that_cannot_be_renewed_stay_and_the_reason_is_one_line(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keys that another account could have read are not renewed: one line, status 1, no change."""
    key_store.write(home, TEXT)
    (home / STAMP).write_text("other-host\n")
    own = public(home)
    os.chmod(home / "keys", 0o755)
    status, out, err = run(capsys, "renew")
    assert (status, out) == (1, "")
    assert err == (
        f"The machine keys in {home}: [Errno 13] {home / 'keys'} is open to other accounts"
        " (mode 0755)\n"
    )
    os.chmod(home / "keys", 0o700)
    assert (home / STAMP).read_text() == "other-host\n" and key_folders(home) == ["keys", STAMP]
    assert public(home) == own and key_store.read(home) == TEXT


def test_a_release_without_guests_renews_the_keys_of_the_home(home: Path) -> None:
    """The script as a release runs it (``KISS_SINGULARITY=0``): a process of its own."""
    key_store.write(home, TEXT)
    own = public(home)
    env = {
        **os.environ,
        "KISS_SINGULARITY": "0",
        "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
    }
    done = subprocess.run(
        [sys.executable, "-m", "kiss.scripts.renew_machine_keys", "renew"],
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert ASKED in done.stdout
    assert public(home) != own and key_store.read(home) == TEXT
