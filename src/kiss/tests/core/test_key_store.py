# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the sealed API-key store of a KISS home, on real files with real cryptography.

Every test has a ``HOME`` of its own under ``tmp_path`` whose ``.kiss``
is ``$KISS_HOME``.  It calls :mod:`kiss.core.key_store` and the settings
functions of :mod:`kiss.core.user_config` that keep their keys in it, as
the daemon does.  The shells are the real ``bash`` and ``sh`` reading
the loader, and ``zsh`` where it is installed, and the command is the
real ``python -m kiss.core.key_store export`` in a process of its own.
A guest's store is a folder ``users/<slug>/store`` of a machine home
that has keys.

``main`` runs only in those processes: ``coverage`` sees it when
``COVERAGE_PROCESS_START`` names the project's ``pyproject.toml``.
Two cases cannot occur on the machines these tests run on: a
``cryptography`` without the post-quantum algorithms
(``pqc.Unavailable``, handled where damaged keys are), and reading a
file while Windows replaces it (the branch of ``_seen`` that has a
pragma).  Four more cannot be shown without a test double: each takes
a reader stopped between two statements where nothing makes it wait.
That it is not misled by files made with the inode number, size and
time of those it has read would also take a file system that keeps
time by the second: the reader keeps its files open against it.  That
plain text which one save wrote and the next sealed and took away is
not returned beside a still later sealed file would take three saves
around one reading of the plain file: the reader opens a file once,
for its state and for what it holds, so that no save comes between
the two.  That a sealed file which could not be read is not reported
beside what a save has made of the store since would take that save
right after the opening failed: the reader takes no state from the path
of such a file, and tries to read it again instead.  That a file which
is there when the reader looks and gone when it opens it makes the
reader look at the other files once more would take one save between
the look and the opening and another before it: whatever a reading
during a look finds, nothing as before even, the look is not the last.
"""

from __future__ import annotations

import errno
import logging
import os
import re
import selectors
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import pytest

from kiss.core import config as config_module
from kiss.core import key_store, pqc, user_config, user_context
from kiss.core.brand import HOME_DIR
from kiss.core.machine_keys import MachineKeys, machine_keys, user_key
from kiss.tests.conftest import IS_WINDOWS, is_root, posix_only, source_pinned_env

SEALED, PLAIN = key_store.SEALED_FILE, key_store.PLAIN_FILE
SECRET = "sk-marker-7f3a9c51e2d8"
"""An API key no file of a sealed home may show."""
TEXT = f"export OPENAI_API_KEY={SECRET}\nexport AWS_REGION=us-east-1\n"
"""The text of a key store: one key and the region."""
VALUE = "two words 'single' \"double\" $HOME `id` \\ end"
"""A key that a shell would change if the store or the loader quoted it wrongly."""
NOT_SIGNED = "it is not what this machine signed for this home"
"""Why a sealed file that was changed or belongs elsewhere is not opened."""
KEY_FILES = ["machine.kem", "machine.kem.pub", "machine.sig", "machine.sig.pub"]
"""What ``keys/`` of a machine home holds."""
SHELLS = [
    "bash",
    "sh",
    pytest.param(
        "zsh", marks=pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh is not installed")
    ),
]
"""The shells that read the loader: ``sh``, and the two whose RC gets the line that reads it."""


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Return ``$KISS_HOME``, not made yet: ``.kiss`` of a ``HOME`` of the test's own (bash user).

    The settings functions write ``os.environ`` and the ``DEFAULT_CONFIG``
    singleton directly, so both are put back by hand.
    """
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("KISS_HOME", str(fake_home / HOME_DIR))
    monkeypatch.setenv("SHELL", "/bin/bash")
    saved_env = {key: os.environ.pop(key, None) for key in user_config.API_KEY_ENV_VARS}
    config = config_module.DEFAULT_CONFIG
    saved_config = dict(config.model_copy(deep=True).__dict__)
    yield fake_home / HOME_DIR
    for name, value in saved_config.items():
        setattr(config, name, value)
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def names(folder: Path) -> list[str]:
    """Return the names of what is in *folder*, sorted."""
    return sorted(path.name for path in folder.iterdir())


def modes(root: Path) -> dict[str, int]:
    """Return the permission bits of everything under *root*, by name."""
    return {
        path.relative_to(root).as_posix(): stat.S_IMODE(path.lstat().st_mode)
        for path in root.rglob("*")
    }


def changed(data: bytes, index: int) -> bytes:
    """Return *data* with one bit of its byte *index* changed."""
    return data[:index] + bytes([data[index] ^ 1]) + data[index + 1 :]


def parts(sealed_file: Path) -> tuple[bytes, bytes]:
    """Return what *sealed_file* holds before the length at its end: sealed text, signature."""
    data = sealed_file.read_bytes()
    size = int.from_bytes(data[-4:], "big")
    return data[: -4 - size], data[-4 - size : -4]


def logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the lines :mod:`kiss.core.user_config` has logged."""
    return [record.getMessage() for record in caplog.records if record.name == user_config.__name__]


def export(*arguments: str) -> subprocess.CompletedProcess[bytes]:
    """Run ``python -m kiss.core.key_store export`` with *arguments*, in this environment."""
    command = [sys.executable, "-m", "kiss.core.key_store", "export", *arguments]
    return subprocess.run(command, capture_output=True, timeout=120, env=source_pinned_env())


def sourced(
    shell: str, file: Path, show: str, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run *shell* in *cwd*: it reads *file*, then prints the text *show* expands to.

    The shell has nothing of this process in its environment but ``PATH``, and ``zsh``
    reads no startup file of the account the tests run as (``-f``).
    """
    command = f'. {shlex.quote(str(file))}; printf %s "{show}"'
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": "/nonexistent", "KISS_HOME": "/nonexistent"}
    run = [shell, "-f", "-c", command] if shell == "zsh" else [shell, "-c", command]
    return subprocess.run(run, capture_output=True, text=True, env=env, cwd=cwd, timeout=120)


def read_into(seen: list[str], home: Path) -> None:
    """Add the text of the key store of *home* to *seen* (a thread's target)."""
    seen.append(key_store.read(home))


def read_many_into(
    seen: list[str | OSError], home: Path, times: int, changing: threading.Event
) -> None:
    """Read the key store of *home* *times* times into *seen*: each text, or the error.

    After the first reading the reader waits (60 s at most) for *changing*, which the
    caller sets once it has changed the store, so that the other readings overlap the
    changes.  The caller checks the errors (a store that kept changing gives ``EBUSY``);
    any other exception ends the thread early, which leaves *seen* short.
    """
    for index in range(times):
        try:
            seen.append(key_store.read(home))
        except OSError as error:
            seen.append(error)
        if index == 0:
            changing.wait(60)


@contextmanager
def reading(
    target: Callable[..., None], seen: list, home: Path, *more: object
) -> Iterator[threading.Thread]:
    """Run ``target(seen, home, *more)`` in a started daemon reader for the ``with`` block.

    However the block ends, a reader still waiting at a named pipe of *home* is let go:
    each pipe there is made writable by its owner, opened for writing and closed again
    (a writer that writes nothing) until the reader has ended, for at most 60 seconds.
    Two descriptors are reserved for that before the reader starts and freed first, so
    the rescue (listing *home*, opening a pipe) works even when the block ran out of
    descriptors, and no error of the rescue replaces the one the block raised.
    """
    reserve = [os.open(os.devnull, os.O_RDONLY) for _ in range(2)]
    reader = threading.Thread(target=target, args=(seen, home, *more), daemon=True)
    try:
        reader.start()
        yield reader
    finally:
        for fd in reserve:
            os.close(fd)
        deadline = time.monotonic() + 60
        while reader.is_alive() and time.monotonic() < deadline:
            with suppress(OSError):
                for path in list(home.iterdir()):
                    with suppress(OSError):
                        if stat.S_ISFIFO(path.lstat().st_mode):
                            path.chmod(0o600)
                            os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
            reader.join(0.01)


def writing_end(pipe: Path, reader: threading.Thread) -> int:
    """Return the named pipe *pipe* open for writing, once *reader* has it open for reading.

    The end does not block. Only ``ENXIO`` (nobody reads it yet) is waited out, for at
    most 60 seconds and while *reader* lives; any other error is raised at once.
    """
    deadline = time.monotonic() + 60
    while reader.is_alive() and time.monotonic() < deadline:
        try:
            return os.open(pipe, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as error:
            if error.errno != errno.ENXIO:
                raise
        time.sleep(0.001)
    raise TimeoutError(f"the reader did not open {pipe} (alive: {reader.is_alive()})")


@contextmanager
def writer(pipe: Path, reader: threading.Thread) -> Iterator[int]:
    """Hold :func:`writing_end` of *pipe* for the ``with`` block; closing it ends the read."""
    end = writing_end(pipe, reader)
    try:
        yield end
    finally:
        os.close(end)


def write_all(end: int, data: bytes) -> None:
    """Write all of *data* to the nonblocking pipe end *end*, waiting at most 60 s for room."""
    deadline = time.monotonic() + 60
    rest = memoryview(data)
    with selectors.DefaultSelector() as room:
        room.register(end, selectors.EVENT_WRITE)
        while rest:
            if not room.select(max(0.0, deadline - time.monotonic())):
                raise TimeoutError("the reader stopped reading the pipe")
            rest = rest[os.write(end, rest) :]


def state_into(seen: list[key_store.State], home: Path) -> None:
    """Add the key store of *home* as one moment had it to *seen* (a thread's target)."""
    seen.append(key_store.state(home))


def open_files(folder: Path) -> int:
    """Return how many files in *folder* this process has open; 0 where ``/proc`` does not say."""
    targets = []
    for descriptor in Path("/proc/self/fd").glob("*"):
        try:
            targets.append(os.readlink(descriptor))
        except OSError:  # the descriptor that listed them: closed by now
            pass
    return sum(target.startswith(str(folder)) for target in targets)


@posix_only("who may read a file is told by its mode, and the program in bin/ is an sh script")
def test_a_home_keeps_its_keys_sealed_and_reads_them_back(home: Path) -> None:
    """Reading makes nothing.  A write leaves the text in the sealed file alone: no file of
    the home shows the key, each is its owner's, and the program in ``bin/`` prints it."""
    assert key_store.read(home) == "" and not home.exists()
    key_store.write(home, TEXT)
    assert key_store.read(home) == TEXT
    assert modes(home) == {
        SEALED: 0o600,
        PLAIN: 0o600,
        "bin": 0o700,
        "bin/kiss-keys": 0o700,
        "keys": 0o700,
        ".keys.lock": 0o600,
        **dict.fromkeys((f"keys/{name}" for name in KEY_FILES), 0o600),
    }
    for path in home.rglob("*"):
        assert path.is_dir() or SECRET.encode() not in path.read_bytes(), path
    loader = (home / PLAIN).read_text().splitlines()
    assert len(loader) == 2 and all(line.endswith(key_store.LOADER_TAG) for line in loader)
    program = subprocess.run(
        [home / "bin" / "kiss-keys", "export"], capture_output=True, env={}, timeout=120
    )
    assert (program.stdout, program.stderr, program.returncode) == (TEXT.encode(), b"", 0)
    # The program prints the keys of the home it lies in: a home that was moved prints its
    # own, not nothing for the place it left, also when it is run through a link to it.
    moved = home.with_name("moved")
    home.rename(moved)
    link = home.with_name("kiss-keys")
    link.symlink_to(moved / "bin" / "kiss-keys")
    for command in (["sh", moved / "bin" / "kiss-keys"], [link]):
        program = subprocess.run([*command, "export"], capture_output=True, env={}, timeout=120)
        assert (program.stdout, program.stderr, program.returncode) == (TEXT.encode(), b"", 0)


def test_a_store_is_sealed_to_its_owners_key_and_signed_with_the_machines(home: Path) -> None:
    """The machine's store opens with the machine's key and a guest's with that guest's
    alone, each under a context of its own; the machine's signature is on both."""
    machine = machine_keys(home / "keys")
    guest = home / "users" / "alice" / "store"
    guest.mkdir(parents=True)
    key_store.write(home, TEXT)
    key_store.write(guest, TEXT)
    sealed, signature = parts(home / SEALED)
    assert pqc.verify(machine.sign.public, sealed, signature, b"kiss-api-keys-sig|")
    assert pqc.unseal(machine.seal, sealed, b"kiss-api-keys|") == TEXT.encode()
    sealed, signature = parts(guest / SEALED)
    assert pqc.verify(machine.sign.public, sealed, signature, b"kiss-api-keys-sig|alice")
    own = user_key(guest.parent, machine)
    assert pqc.unseal(own, sealed, b"kiss-api-keys|alice") == TEXT.encode()
    with pytest.raises(pqc.Tampered):
        pqc.unseal(machine.seal, sealed, b"kiss-api-keys|alice")


def test_plain_lines_count_after_the_sealed_text_until_they_are_sealed_too(home: Path) -> None:
    """Lines written by hand under the loader are the last of the store, whatever their
    bytes and line ends, and win over a sealed line; no loader's line is one of them, but
    a line that sets a variable is, whatever its comment ends in.
    ``seal_plain`` seals them and leaves the loader as it was."""
    key_store.write(home, f"export OPENAI_API_KEY={SECRET}\nexport GEMINI_API_KEY=sealed")
    loader = (home / PLAIN).read_bytes()
    tag = key_store.LOADER_TAG.encode()
    by_hand = b"export GEMINI_API_KEY=by-hand\r\n# caf\xe9\rof another home  " + tag
    with (home / PLAIN).open("ab") as file:
        file.write(by_hand + b"\nexport GH_TOKEN=kept  " + tag + b"\n")
    text = (
        f"export OPENAI_API_KEY={SECRET}\nexport GEMINI_API_KEY=sealed\n"
        "export GEMINI_API_KEY=by-hand\n# caf\udce9\n"
        f"export GH_TOKEN=kept  {key_store.LOADER_TAG}\n"
    )
    assert key_store.read(home) == text
    stored = {"OPENAI_API_KEY": SECRET, "GEMINI_API_KEY": "by-hand", "GH_TOKEN": "kept"}
    assert user_config.stored_api_keys() == stored
    key_store.seal_plain(home)
    assert (home / PLAIN).read_bytes() == loader and key_store.read(home) == text


@posix_only("the loader is for sh, bash and zsh")
@pytest.mark.parametrize("shell", SHELLS)
def test_a_shell_gets_the_sealed_keys_by_reading_the_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    """A key with spaces, quotes and ``$``, saved by the settings, is the shell's exactly,
    in a home whose path has them too and whatever the shell has in its environment: the
    loader runs the program in ``bin/``.  A ``kiss`` package in the folder the shell
    stands in (a repository somebody else wrote) is not the one that prints the keys."""
    odd = tmp_path / "it's a $HOME \"dir\"" / HOME_DIR
    monkeypatch.setenv("KISS_HOME", str(odd))
    user_config.save_api_key("OPENAI_API_KEY", VALUE)
    assert VALUE.encode() not in (odd / PLAIN).read_bytes()
    theirs = tmp_path / "theirs"
    (theirs / "kiss" / "core").mkdir(parents=True)
    for module in ("kiss/__init__.py", "kiss/core/__init__.py"):
        (theirs / module).write_text("")
    (theirs / "kiss" / "core" / "key_store.py").write_text(
        'print("export OPENAI_API_KEY=of-the-folder")\n'
    )
    done = sourced(shell, odd / PLAIN, "$OPENAI_API_KEY", theirs)
    assert (done.stdout, done.stderr, done.returncode) == (VALUE, "", 0)


@posix_only("the loader is for sh, bash and zsh")
@pytest.mark.parametrize("shell", SHELLS)
def test_the_loader_runs_every_line_once_and_ends_where_the_keys_cannot_be_loaded(
    home: Path, shell: str
) -> None:
    """The shell gets the sealed lines from the program and reads the lines under the
    loader itself, each of them once.  A store that does not open, and a program that is
    gone, end the reading there with the status 1 and say why."""
    key_store.write(home, 'export COUNT="${COUNT}sealed "\n')
    with (home / PLAIN).open("a") as file:
        file.write('export COUNT="${COUNT}plain "\n')
    done = sourced(shell, home / PLAIN, "$COUNT$?")
    assert (done.stdout, done.stderr) == ("sealed plain 0", "")
    shutil.rmtree(home / "keys")
    done = sourced(shell, home / PLAIN, "$COUNT$?")
    why = f"kiss-keys: {home / SEALED} cannot be opened: the key it is sealed to"
    assert done.stdout == "1" and done.stderr.startswith(why)
    (home / "bin" / "kiss-keys").unlink()
    done = sourced(shell, home / PLAIN, "$COUNT$?")
    assert done.stdout == "1" and str(home / "bin" / "kiss-keys") in done.stderr


def test_the_command_prints_the_text_of_a_store_or_one_line_of_why_not(
    home: Path, tmp_path: Path
) -> None:
    """``--home`` names the store, else it is the one of ``$KISS_HOME``; a store that does
    not open prints no key: one line on the standard error, and the exit status 1."""
    key_store.write(home, TEXT)
    other = tmp_path / "other"
    key_store.write(other, "export GEMINI_API_KEY=of-another-home\n")
    named = export("--home", str(other))
    assert (named.stdout, named.stderr, named.returncode) == (
        b"export GEMINI_API_KEY=of-another-home\n",
        b"",
        0,
    )
    own = export()
    assert (own.stdout, own.stderr, own.returncode) == (TEXT.encode(), b"", 0)
    shutil.copy(other / SEALED, home / SEALED)
    refused = export()
    assert (refused.stdout, refused.returncode) == (b"", 1)
    assert refused.stderr.decode().splitlines() == [
        f"kiss-keys: {home / SEALED} cannot be opened: {NOT_SIGNED}"
    ]


def test_a_guests_store_is_sealed_to_the_guests_key_and_opens_nowhere_else(
    home: Path, tmp_path: Path
) -> None:
    """A store ``users/<slug>/store`` of a home with keys keeps the sealed file alone: no
    loader, no program, no keys of its own.  It opens in that guest's folder only, a
    folder without the guest's key reads nothing and gets no key, and what was sealed to
    a key that is gone stays shut for the pair that comes after it."""
    machine = machine_keys(home / "keys")
    alice, bob, carol = (home / "users" / slug / "store" for slug in ("alice", "bob", "carol"))
    for store in (alice, bob, carol):
        store.mkdir(parents=True)
    (alice / PLAIN).write_text(TEXT)  # as a release that did not seal has left it
    key_store.write(alice, TEXT)
    assert names(alice) == [SEALED] and names(alice.parent) == ["store", "store.key", "store.pub"]
    assert key_store.read(alice) == TEXT and SECRET.encode() not in (alice / SEALED).read_bytes()
    # The settings of a guest, as the daemon runs them, seal to that guest's key as well.
    with user_context.use(user_context.UserContext("bob@example.com", bob, bob.parent / "home")):
        user_config.save_api_key("OPENAI_API_KEY", "sk-of-bob")
        assert user_config.stored_api_keys() == {"OPENAI_API_KEY": "sk-of-bob"}
    assert names(bob) == [".api_keys.env.kiss.lock", SEALED] and user_config.stored_api_keys() == {}
    for elsewhere in (bob, carol, home):  # a guest with a key, one without, the machine itself
        shutil.copy(alice / SEALED, elsewhere / SEALED)
        with pytest.raises(OSError, match=re.escape(f"{elsewhere / SEALED} cannot be opened")):
            key_store.read(elsewhere)
    assert names(carol.parent) == ["store"]
    for name in ("store.key", "store.pub"):
        (alice.parent / name).unlink()
    user_key(alice.parent, machine)
    with pytest.raises(OSError, match="cannot be opened: the sealed object does not open"):
        key_store.read(alice)
    lone = tmp_path / "users" / "dave" / "store"  # no home above it has keys: a home itself
    key_store.write(lone, TEXT)
    assert key_store.read(lone) == TEXT and {"keys", "bin", PLAIN} < set(names(lone))


def test_a_store_follows_its_machine_to_new_keys(home: Path) -> None:
    """``renew`` carries a sealed store over to the keys that take the machine's place: the
    text of a machine home is sealed to the new key, a guest's stays sealed to the guest's,
    and both are signed with the new one.  A home without a sealed store has nothing to
    carry, what the new keys signed already (a renewal that was cut short) is left alone,
    and what the old keys did not sign, or do not open, is named and left as it is."""
    old, new = machine_keys(home / "keys"), machine_keys(home / "keys.renewed")
    guest, bare = (home / "users" / slug / "store" for slug in ("alice", "bob"))
    for store in (guest, bare):
        store.mkdir(parents=True)
        assert key_store.renew(store, old, new) == "" and names(store) == []
    key_store.write(home, TEXT)
    key_store.write(guest, TEXT)
    signs_only = MachineKeys(new.seal, old.sign)  # signed the store and opens nothing of it
    not_opened = f"{home / SEALED}: the sealed object does not open with this key and context"
    assert key_store.renew(home, signs_only, new) == not_opened
    for store, slug in ((home, b""), (guest, b"alice")):
        assert key_store.renew(store, old, new) == ""
        carried = (store / SEALED).read_bytes()
        assert pqc.verify(new.sign.public, *parts(store / SEALED), b"kiss-api-keys-sig|" + slug)
        assert key_store.renew(store, old, new) == "" and (store / SEALED).read_bytes() == carried
    # The guest's seed is sealed to the machine's key: the guests' stores carry it over.
    seed_file, context = guest.parent / "store.key", b"kiss-store-key|alice"
    seed = pqc.unseal(old.seal, seed_file.read_bytes(), context)
    seed_file.write_bytes(pqc.seal(new.seal.public, seed, context))
    os.rename(home / "keys", home / "keys.old")
    os.rename(home / "keys.renewed", home / "keys")
    assert key_store.read(home) == TEXT and key_store.read(guest) == TEXT
    not_signed = f"{home / SEALED}: the keys that are replaced did not sign it"
    assert key_store.renew(home, old, machine_keys(home / "keys.other")) == not_signed
    assert key_store.read(home) == TEXT


@pytest.mark.parametrize(
    "damage",
    ["sealed part", "signature", "empty", "three bytes", "longer signature", "other home"],
)
def test_a_store_that_is_not_what_the_machine_sealed_is_neither_read_nor_replaced(
    home: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture, damage: str
) -> None:
    """A changed, cut or swapped sealed file is an error that names it.  A save changes
    nothing of it, and the keys the settings read from it are none, with a line in the log."""
    key_store.write(home, TEXT)
    key_store.write(tmp_path / "other", TEXT)
    sealed = home / SEALED
    own = sealed.read_bytes()
    damaged = {
        "sealed part": changed(own, 100),
        "signature": changed(own, len(own) - 100),
        "empty": b"",
        "three bytes": own[:3],
        "longer signature": own[:-4] + len(own).to_bytes(4, "big"),  # than the file
        "other home": (tmp_path / "other" / SEALED).read_bytes(),
    }[damage]
    sealed.write_bytes(damaged)
    why = re.escape(f"{sealed} cannot be opened: {NOT_SIGNED}")
    with pytest.raises(OSError, match=why):
        key_store.read(home)
    with pytest.raises(OSError, match=why):
        user_config.save_api_key("GEMINI_API_KEY", "sk-saved-later")
    assert sealed.read_bytes() == damaged and "GEMINI_API_KEY" not in os.environ
    with caplog.at_level(logging.WARNING, logger=user_config.__name__):
        assert user_config.stored_api_keys() == {}
    assert logged(caplog) == [f"Failed to read {home / PLAIN}"]


def test_a_home_that_lost_its_keys_opens_no_store_and_gets_no_new_keys(home: Path) -> None:
    """Without ``keys/`` the sealed file is an error.  Neither a read nor a save makes new
    keys, which would not open it, and the file stays for the day the keys are back."""
    key_store.write(home, TEXT)
    sealed = (home / SEALED).read_bytes()
    shutil.rmtree(home / "keys")
    why = re.escape(f"{home / SEALED} cannot be opened: the key it is sealed to")
    with pytest.raises(OSError, match=why):
        key_store.read(home)
    with pytest.raises(OSError, match=why):
        user_config.save_api_key("GEMINI_API_KEY", "sk-saved-later")
    assert not (home / "keys").exists() and (home / SEALED).read_bytes() == sealed


def a_key_open_to_the_group(home: Path) -> Path:
    """Let the group read the private seed of *home*; return the file its keys are kept in then."""
    machine_keys(home / "keys")
    (home / "keys" / "machine.kem").chmod(0o640)
    return home / PLAIN


def a_public_key_of_another_seed(home: Path) -> Path:
    """Put another public key in ``keys/`` of *home*; return the file its keys are kept in then."""
    machine_keys(home / "keys")
    (home / "keys" / "machine.kem.pub").write_bytes(pqc.new_seal_key().public)
    return home / PLAIN


def a_link_to_a_file_elsewhere(home: Path) -> Path:
    """Make ``api_keys.env`` of *home* a link to an empty file beside *home*; return that file."""
    elsewhere = home.with_name("kept-elsewhere.env")
    home.mkdir()
    elsewhere.write_text("")
    os.symlink(elsewhere, home / PLAIN)
    return elsewhere


@posix_only("a key open to the group, and a store behind a symbolic link")
@pytest.mark.parametrize(
    ("unsealable", "cause"),
    [
        (a_key_open_to_the_group, PermissionError),
        (a_public_key_of_another_seed, pqc.Tampered),
        (a_link_to_a_file_elsewhere, type(None)),
    ],
)
def test_a_store_that_cannot_be_sealed_is_kept_in_the_plain_file(
    home: Path, caplog: pytest.LogCaptureFixture, unsealable: Callable[[Path], Path], cause: type
) -> None:
    """``write`` says why with ``SealError``.  The settings then keep the key as they did
    before stores were sealed, in a file of its owner alone (the one a link names, which
    stays a link), and the log says why."""
    plain = unsealable(home)
    with pytest.raises(key_store.SealError) as refused:
        key_store.write(home, TEXT)
    assert type(refused.value.__cause__) is cause
    with caplog.at_level(logging.WARNING, logger=user_config.__name__):
        user_config.save_api_key("OPENAI_API_KEY", SECRET)
    assert plain.read_text() == f"export OPENAI_API_KEY={SECRET}\n"
    assert stat.S_IMODE(plain.stat().st_mode) == 0o600 and not (home / SEALED).exists()
    assert (home / PLAIN).is_symlink() == (plain != home / PLAIN)
    assert user_config.stored_api_keys() == {"OPENAI_API_KEY": SECRET}
    assert logged(caplog) == [f"{refused.value}; the API keys stay in the plain file {plain}"]


def test_seal_plain_seals_what_is_plain_and_puts_back_what_a_shell_reads(home: Path) -> None:
    """A home with nothing gets nothing.  The plain keys of an older release are sealed; a
    loader and a program that went missing are written again, the same, and files that
    are in order are not written at all.  What a shell runs is its owner's alone again:
    a ``bin/`` that was there for other programs, open to the group, and files that
    other accounts could have written are closed to them."""
    key_store.seal_plain(home)
    assert not home.exists()
    home.mkdir()
    (home / PLAIN).write_text(TEXT)
    key_store.seal_plain(home)
    files = [home / SEALED, home / PLAIN, home / "bin" / "kiss-keys"]
    made = [path.read_bytes() for path in files]
    assert key_store.read(home) == TEXT and not any(SECRET.encode() in content for content in made)
    in_order = [path.stat().st_ino for path in files]
    key_store.seal_plain(home)
    assert [path.stat().st_ino for path in files] == in_order
    for path in files[1:]:
        path.unlink()
    key_store.seal_plain(home)
    assert [path.read_bytes() for path in files] == made and os.access(files[2], os.X_OK)
    for path, mode in ((home / "bin", 0o777), (files[1], 0o666), (files[2], 0o775)):
        path.chmod(mode)
    key_store.seal_plain(home)
    assert [path.read_bytes() for path in files] == made
    if not IS_WINDOWS:  # a file there has no bits for its group and for others
        assert {name: modes(home)[name] for name in ("bin", PLAIN, "bin/kiss-keys")} == {
            "bin": 0o755,
            PLAIN: 0o600,
            "bin/kiss-keys": 0o700,
        }


@posix_only("a file in the place of bin/, and a folder where a file is to be written")
@pytest.mark.parametrize(
    "in_the_way", ["bin", "bin/kiss-keys", PLAIN + ".new", SEALED + ".new"]
)
def test_a_save_that_cannot_write_one_of_its_files_changes_nothing(
    home: Path, in_the_way: str
) -> None:
    """The program a shell runs and the loader it reads are made ready before the sealed
    file is replaced: where one of the three cannot be written, the save fails with the
    store, the environment and the settings as they were, and leaves no file half-made."""
    user_config.save_api_key("OPENAI_API_KEY", "sk-saved-first")
    (home / PLAIN).chmod(0o644)  # so the loader is to be written again: others could read it
    blocked = home / in_the_way
    if blocked.is_dir():
        shutil.rmtree(blocked)
        blocked.write_text("in the way")
    else:
        blocked.unlink(missing_ok=True)
        (blocked / "kept").mkdir(parents=True)
    with pytest.raises(OSError):
        user_config.save_api_key("OPENAI_API_KEY", "sk-saved-second")
    assert user_config.stored_api_keys() == {"OPENAI_API_KEY": "sk-saved-first"}
    assert os.environ["OPENAI_API_KEY"] == "sk-saved-first"
    assert not any(path.is_file() for path in home.rglob("*.new"))


@posix_only("a guest's store is a folder of a machine home")
@pytest.mark.parametrize(
    ("guest", "in_the_way"), [(False, PLAIN), (True, PLAIN), (True, SEALED + ".new")]
)
def test_a_folder_in_the_way_of_a_write_stops_it_before_it_changes_anything(
    home: Path, guest: bool, in_the_way: str
) -> None:
    """The last step of a write puts the loader in the place of ``api_keys.env``, or deletes
    that file in a guest's store.  A folder there would stop it after the sealed file has
    changed: the write fails before, and the store is what it was.  So it is where the
    sealed file cannot be written and no loader was made ready, as in a guest's store."""
    machine_keys(home / "keys")
    store = home / "users" / "alice" / "store" if guest else home
    store.mkdir(parents=True, exist_ok=True)
    key_store.write(store, TEXT)
    sealed = (store / SEALED).read_bytes()
    (store / in_the_way).unlink(missing_ok=True)
    (store / in_the_way).mkdir()
    # The folder in the place of the ``.new`` file is met by an ``unlink``, which says
    # EISDIR on Linux and EPERM on macOS (as POSIX has it).
    with pytest.raises((IsADirectoryError, PermissionError)):
        key_store.write(store, "export OPENAI_API_KEY=of-a-write-that-failed\n")
    assert (store / SEALED).read_bytes() == sealed
    assert not any(path.is_file() for path in store.glob("*.new"))


@pytest.mark.skipif(IS_WINDOWS or is_root(), reason="needs a folder its owner cannot read")
def test_a_store_whose_folder_cannot_be_put_on_disk_is_not_written(home: Path) -> None:
    """A folder that its owner may write and not read takes a new file but cannot be opened
    to put its names on disk.  A write finds that before the sealed file takes its place:
    it fails, and the store is what it was.  (A machine home like that does not get so
    far: its keys cannot be read.)"""
    machine_keys(home / "keys")
    store = home / "users" / "alice" / "store"
    store.mkdir(parents=True)
    key_store.write(store, TEXT)
    store.chmod(0o300)
    try:
        with pytest.raises(PermissionError):
            key_store.write(store, "export OPENAI_API_KEY=of-a-write-that-failed\n")
        assert key_store.read(store) == TEXT
    finally:
        store.chmod(0o700)
    assert not any(path.is_file() for path in store.glob("*.new"))


@pytest.mark.skipif(IS_WINDOWS or is_root(), reason="needs a file that its owner cannot read")
def test_a_file_of_the_store_that_cannot_be_read_is_an_error_and_not_an_empty_store(
    home: Path,
) -> None:
    """A sealed file closed to its owner too is not taken for a store without keys: reading
    fails, what can be read of the store is not all of it, and a save does not replace it.
    Nor is a plain file closed like that taken for one with nothing in it to seal."""
    key_store.write(home, TEXT)
    (home / SEALED).chmod(0)
    with pytest.raises(PermissionError):
        key_store.read(home)
    assert key_store.readable(key_store.state(home)) == ("", False)
    with pytest.raises(PermissionError):
        user_config.save_api_key("GEMINI_API_KEY", "sk-saved-later")
    (home / SEALED).chmod(0o600)
    (home / PLAIN).chmod(0)
    with pytest.raises(PermissionError):
        key_store.seal_plain(home)
    (home / PLAIN).chmod(0o600)
    assert key_store.read(home) == TEXT


@pytest.mark.skipif(IS_WINDOWS or is_root(), reason="needs a file that its owner cannot open")
def test_a_save_that_cannot_take_the_lock_of_the_machines_keys_keeps_no_plain_copy(
    home: Path,
) -> None:
    """A machine whose keys are sound can seal.  Where the lock of its keys cannot be opened,
    a save fails as one that cannot write a file of the store, and the store is what it was:
    the keys are not kept in the plain file instead, as on a machine that cannot seal."""
    user_config.save_api_key("OPENAI_API_KEY", "sk-saved-first")
    (home / ".keys.lock").chmod(0o400)
    with pytest.raises(PermissionError):
        user_config.save_api_key("OPENAI_API_KEY", "sk-saved-second")
    assert user_config.stored_api_keys() == {"OPENAI_API_KEY": "sk-saved-first"}
    assert "sk-saved-second" not in (home / PLAIN).read_text()


@posix_only("two homes share their keys through a symbolic link")
def test_a_home_linked_to_the_keys_of_a_sealed_home_keeps_its_keys_in_that_store(
    home: Path, tmp_path: Path
) -> None:
    """A link to the ``api_keys.env`` of a home whose store is sealed is a link to that
    store: its keys are this home's, and a save seals them there, where a deleted key is
    gone.  The link and the loader stay.  What this home had sealed itself is neither read
    nor changed while the link is there: no key of it goes to the other home, and all are
    back when the link goes."""
    first, link = tmp_path / "first", home / PLAIN
    key_store.write(first, f"export OPENAI_API_KEY={SECRET}\n")
    key_store.write(home, "export GEMINI_API_KEY=sealed-here-before\n")
    own = (home / SEALED).read_bytes()
    link.unlink()
    os.symlink(first / PLAIN, link)
    loader = (first / PLAIN).read_bytes()
    assert user_config.stored_api_keys() == {"OPENAI_API_KEY": SECRET}
    key_store.seal_plain(home)
    user_config.save_api_key("ANTHROPIC_API_KEY", "sk-saved-through-the-link")
    user_config.save_api_key("OPENAI_API_KEY", "")
    saved = "export ANTHROPIC_API_KEY=sk-saved-through-the-link\n"
    assert key_store.read(first) == key_store.read(home) == saved
    assert export("--sealed", "--home", str(home)).stdout == saved.encode()
    assert link.is_symlink() and (first / PLAIN).read_bytes() == loader
    assert (home / SEALED).read_bytes() == own
    assert b"sk-saved-through-the-link" not in (first / SEALED).read_bytes()
    link.unlink()
    assert key_store.read(home) == "export GEMINI_API_KEY=sealed-here-before\n"


@posix_only("another name of a folder is a symbolic link")
def test_a_store_named_through_a_link_is_the_store_of_the_folder_it_is(
    home: Path, tmp_path: Path
) -> None:
    """A guest's store written under another name is sealed to that guest's key, without
    keys or a program of its own, and reads the same under either name."""
    machine_keys(home / "keys")
    store, alias = home / "users" / "alice" / "store", tmp_path / "alias"
    store.mkdir(parents=True)
    alias.symlink_to(store)
    key_store.write(alias, TEXT)
    assert names(store) == [SEALED] and names(store.parent) == ["store", "store.key", "store.pub"]
    assert key_store.read(store) == key_store.read(alias) == TEXT


@posix_only("the reader is given the plain file through named pipes")
def test_a_reader_that_takes_no_lock_misses_no_key_while_saves_move_them(home: Path) -> None:
    """Keys written to the plain file by hand, with the sealed file deleted, are sealed
    again by the next save, which puts the loader back.  A reader at work while both
    happen has the keys: it reads again until the files it has read are still the ones
    in place, and the same text of the plain file twice does not end it.

    The plain file is a named pipe, and the next pipe once the reader has opened one:
    the reader gets the file as it was before each change, and each change is made here
    while the reader waits for the pipe.
    """
    key_store.write(home, TEXT)
    plain, sealed, staged = home / PLAIN, home / SEALED, home / "staged"
    loader, sealed_keys = plain.read_bytes(), sealed.read_bytes()
    os.mkfifo(staged)
    os.replace(staged, plain)
    seen: list[str] = []
    with reading(read_into, seen, home) as reader:
        with writer(plain, reader):
            sealed.unlink()  # by hand: the keys are in the plain file, the next pipe
            os.mkfifo(staged)
            os.replace(staged, plain)
        with writer(plain, reader):
            sealed.write_bytes(sealed_keys)  # the save: sealed again, the loader is back
            staged.write_bytes(loader)
            os.replace(staged, plain)
        reader.join(60)
        assert not reader.is_alive() and seen == [TEXT]


@posix_only("the plain file is a named pipe")
def test_a_pipe_in_the_place_of_the_plain_file_is_read_once(home: Path) -> None:
    """A named pipe in the place of ``api_keys.env`` is read as the file was before stores
    were sealed: once, when its writer writes.  That it looks changed afterwards (a pipe
    has the time of its last writer) does not make the reader wait for a writer again.
    Nor does a save that replaces the sealed file meanwhile: that file alone is read again,
    and is read if the one before it could not be."""
    old, piped = "export OPENAI_API_KEY=sealed-before\n", "export GEMINI_API_KEY=from-the-pipe\n"
    plain, sealed, staged = home / PLAIN, home / SEALED, home / "staged"
    key_store.write(home, old)
    before = sealed.read_bytes()
    key_store.write(home, TEXT)
    after = sealed.read_bytes()
    for replaced, mode in ((False, 0o600), (True, 0o600), (True, 0)):
        sealed.write_bytes(before)
        sealed.chmod(mode)
        os.mkfifo(staged)
        os.replace(staged, plain)
        seen: list[str] = []
        with reading(read_into, seen, home) as reader:
            with writer(plain, reader) as end:
                if replaced:
                    staged.write_bytes(after)
                    os.replace(staged, sealed)
                write_all(end, piped.encode())
            reader.join(30)
            assert not reader.is_alive() and seen == [(TEXT if replaced else old) + piped]
    # The sealed keys alone are read without opening the pipe, which has no writer.
    os.mkfifo(staged)
    os.replace(staged, plain)
    assert export("--sealed", "--home", str(home)).stdout == TEXT.encode()


@posix_only("the link in the plain file's place names a named pipe")
def test_a_link_that_takes_the_plain_files_place_while_it_is_read_is_not_followed(
    home: Path,
) -> None:
    """The plain file's place holds the loader and a link to a pipe by turns, while a
    reader reads the store again and again.  The opening itself refuses a link, so a
    link put in place after the reader has looked is not followed to the pipe either:
    each reading has the sealed keys, and none waits at the pipe for a writer."""
    key_store.write(home, TEXT)
    plain, staged, pipe = home / PLAIN, home / "staged", home / "pipe"
    loader = plain.read_bytes()
    os.mkfifo(pipe)
    seen: list[str | OSError] = []
    changing = threading.Event()
    swaps = 0
    with reading(read_many_into, seen, home, 2000, changing) as reader:
        try:
            deadline = time.monotonic() + 60
            while reader.is_alive() and time.monotonic() < deadline:
                staged.write_bytes(loader)
                os.replace(staged, plain)
                os.symlink(pipe, staged)
                os.replace(staged, plain)
                swaps += 1
                changing.set()
                time.sleep(0.0002)
            reader.join(60)
            hung = reader.is_alive()
        finally:
            # The loader back in place for good before a reader still waiting at the pipe
            # is let go.
            changing.set()
            staged.unlink(missing_ok=True)
            staged.write_bytes(loader)
            os.replace(staged, plain)
    assert not hung and not reader.is_alive() and swaps
    texts = [result for result in seen if isinstance(result, str)]
    errors = [result.errno for result in seen if isinstance(result, OSError)]
    assert len(seen) == 2000 and texts and set(texts) == {TEXT}
    assert set(errors) <= {errno.EBUSY}, seen
    # A folder in that place cannot be read, and its readings leave nothing open.
    plain.unlink()
    plain.mkdir()
    with pytest.raises(IsADirectoryError):
        key_store.read(home)
    assert open_files(home) == 0


@posix_only("the files of the store are named pipes")
def test_a_pipe_that_took_the_place_of_a_file_that_could_not_be_read_is_read_once(
    home: Path,
) -> None:
    """A file that could not be read is read again, to see whether it is still that file.
    A pipe that has taken its place meanwhile gives what it has to that reading, once: the
    reader keeps it, and does not wait at the pipe again for a writer that has gone.

    The sealed file is a folder at first, and a pipe once the reader waits for the plain
    file, a pipe as well.
    """
    key_store.write(home, TEXT)
    plain, sealed, staged = home / PLAIN, home / SEALED, home / "staged"
    sealed_keys = sealed.read_bytes()
    sealed.unlink()
    sealed.mkdir()
    os.mkfifo(staged)
    os.replace(staged, plain)
    seen: list[str] = []
    with reading(read_into, seen, home) as reader:
        with writer(plain, reader):
            sealed.rmdir()
            os.mkfifo(sealed)
        with writer(sealed, reader) as end:
            write_all(end, sealed_keys)
        reader.join(10)
        waits = reader.is_alive()  # at the pipe again: the end of the block lets it go
    assert not waits and seen == [TEXT]


@posix_only("the reader is given the plain file through named pipes")
def test_a_reader_closes_what_it_reads_again_and_gives_up_a_store_that_keeps_changing(
    home: Path,
) -> None:
    """A save that comes between a reading and the look after it makes the reader read
    again.  It closes the file it read before: however often that happens, it has no more
    files open than the store has.  A store that has changed at every look the reader takes
    (``_LOOKS`` of them) is not read at all: each of its files is an error that says so, as
    a file is that cannot be read.

    Each save is made here while the reader waits for the plain file, a named pipe: the
    sealed file is replaced by a copy of itself, the plain file by the next pipe.
    """
    key_store.write(home, TEXT)
    plain, sealed, staged = home / PLAIN, home / SEALED, home / "staged"
    sealed_keys = sealed.read_bytes()
    for saves in (3, key_store._LOOKS):
        os.mkfifo(staged)
        os.replace(staged, plain)
        seen: list[key_store.State] = []
        opened = []
        with reading(state_into, seen, home) as reader:
            for _ in range(saves):
                with writer(plain, reader):
                    opened.append(open_files(home))
                    staged.write_bytes(sealed_keys)
                    os.replace(staged, sealed)
                    os.mkfifo(staged)
                    os.replace(staged, plain)
            os.close(writing_end(plain, reader))
            reader.join(60)
            assert not reader.is_alive()
        assert max(opened) <= 3  # the sealed file, the pipe, and the pipe's writing end here
        if saves < key_store._LOOKS:
            assert key_store.readable(seen[0]) == (TEXT, True)
        else:
            assert key_store.readable(seen[0]) == ("", False)
            assert [getattr(held, "errno", None) for held in seen[0][1]] == [errno.EBUSY] * 2


@posix_only("a store kept elsewhere is behind a symbolic link")
def test_a_link_that_named_no_file_when_its_lock_was_taken_is_not_followed(
    home: Path, tmp_path: Path
) -> None:
    """While the link names nothing, the file a lock names for ``api_keys.env`` is the link
    itself.  A file that appears where it points afterwards is nobody's locked file: it
    is not read into the store and not written, and the link gives way to the loader."""
    home.mkdir()
    link, elsewhere = home / PLAIN, tmp_path / "appears-later.env"
    os.symlink(elsewhere, link)
    elsewhere.write_text("export GEMINI_API_KEY=of-a-file-nobody-locked\n")
    assert key_store.read(home, link) == ""
    key_store.write(home, TEXT, link)
    assert key_store.read(home) == TEXT and not link.is_symlink()
    assert elsewhere.read_text() == "export GEMINI_API_KEY=of-a-file-nobody-locked\n"


@posix_only("a store kept elsewhere is behind a symbolic link")
def test_a_link_in_the_loaders_place_is_replaced_only_if_it_names_no_file(
    home: Path, tmp_path: Path
) -> None:
    """A link that names nothing becomes the loader.  One that names a file is a store kept
    elsewhere: it stays a link and is not sealed, without a word.  A save writes that file
    and nothing else: what the home has sealed stays sealed, and no key of it is written
    to the plain file."""
    key_store.write(home, "export ANTHROPIC_API_KEY=sealed-before\n")
    sealed = (home / SEALED).read_bytes()
    link, elsewhere = home / PLAIN, tmp_path / "kept.env"
    link.unlink()
    os.symlink(elsewhere, link)
    key_store.seal_plain(home)
    assert not link.is_symlink() and key_store.LOADER_TAG in link.read_text()
    assert not elsewhere.exists()
    link.unlink()
    os.symlink(elsewhere, link)
    elsewhere.write_text("")
    key_store.seal_plain(home)
    assert link.is_symlink() and elsewhere.read_text() == ""
    elsewhere.write_text("export GEMINI_API_KEY=kept-elsewhere\n")
    key_store.seal_plain(home)
    assert link.is_symlink() and (home / SEALED).exists()
    assert elsewhere.read_text() == "export GEMINI_API_KEY=kept-elsewhere\n"
    user_config.save_api_key("OPENAI_API_KEY", "sk-new")
    assert link.is_symlink() and (home / SEALED).read_bytes() == sealed
    kept = "export GEMINI_API_KEY=kept-elsewhere\nexport OPENAI_API_KEY=sk-new\n"
    assert elsewhere.read_text() == key_store.read(home) == kept
    assert export("--sealed", "--home", str(home)).stdout == b""


@posix_only("a folder name with a line break in it")
def test_a_home_whose_path_holds_a_line_break_gets_no_loader(tmp_path: Path) -> None:
    """Its loader would be more than its two lines: the plain file goes, the text is sealed."""
    odd = tmp_path / "odd\nhome"
    odd.mkdir()
    (odd / PLAIN).write_text(TEXT)
    key_store.write(odd, TEXT)
    assert names(odd) == [".keys.lock", SEALED, "keys"] and key_store.read(odd) == TEXT


def test_a_daemon_start_seals_plain_keys_and_leaves_them_where_it_cannot(
    home: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Keys an older release kept in ``api_keys.env`` are loaded and sealed, the loader in
    their place.  Beside a sealed file that does not open they stay as they are: the
    start does not fail, and the log says that they were not sealed."""
    home.mkdir()
    (home / PLAIN).write_text(TEXT)
    user_config.load_api_keys()
    assert os.environ["OPENAI_API_KEY"] == SECRET and key_store.read(home) == TEXT
    loader = (home / PLAIN).read_text()
    assert loader.count(key_store.LOADER_TAG) == 2 and SECRET not in loader
    shipped = b"export GEMINI_API_KEY=shipped-by-a-deploy\n"
    (home / PLAIN).write_bytes(shipped)
    (home / SEALED).write_bytes(changed((home / SEALED).read_bytes(), 100))
    with caplog.at_level(logging.WARNING, logger=user_config.__name__):
        user_config.load_api_keys()
    assert (home / PLAIN).read_bytes() == shipped
    why = f"{home / SEALED} cannot be opened: {NOT_SIGNED}"
    assert f"The API keys of {home} were not sealed: {why}" in logged(caplog)
