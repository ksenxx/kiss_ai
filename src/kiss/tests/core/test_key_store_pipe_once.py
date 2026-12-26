# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a named pipe in the place of ``api_keys.env`` gives its text once per process.

A pipe gives what its writer wrote to the first reading, and a writer that has gone
gives nothing more.  One start of the daemon reads the store three times, and every
tool result reads it again: each reading after the first has what the first one got
and does not wait at the pipe.  Real pipes, real files and real cryptography, with the
home, the readers and the writing ends of ``test_key_store``.

A reader that waits at a pipe again is let go when its block ends (``reading``), so a
failing test ends within its bounds.  Two readers that come to one pipe together are
set one behind the other with the ``sys.monitoring`` pause of
:mod:`kiss.tests.server.pause`.
"""

from __future__ import annotations

import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest

from kiss.core import key_store, user_config
from kiss.tests.conftest import posix_only
from kiss.tests.core.test_key_store import (  # noqa: F401 - home is the fixture of every test
    PLAIN,
    SEALED,
    a_key_open_to_the_group,
    home,
    reading,
    write_all,
    writer,
)
from kiss.tests.server.pause import Pause

PIPED = "export OPENAI_API_KEY=from-the-pipe\n"
"""What the writer of the first pipe writes, once."""

LATER = "export OPENAI_API_KEY=from-the-next-pipe\n"
"""What the writer of the pipe put in its place writes."""


def load_into(seen: list[str], folder: Path) -> None:
    """Load the keys as a daemon start does, then read the store of *folder* as a tool result does.

    Adds the loaded key and the text of the store to *seen* (a thread's target).
    """
    user_config.load_api_keys()
    seen.append(os.environ.get("OPENAI_API_KEY", ""))
    seen.append(key_store.readable(key_store.state(folder))[0])


def read_twice_into(seen: list[str], folder: Path) -> None:
    """Add two readings of the key store of *folder* to *seen* (a thread's target)."""
    seen.append(key_store.read(folder))
    seen.append(key_store.readable(key_store.state(folder))[0])


def read_into(seen: list[str], folder: Path) -> None:
    """Add one reading of the key store of *folder* to *seen* (a thread's target)."""
    seen.append(key_store.read(folder))


def write_once(pipe: Path, reader: threading.Thread, data: bytes) -> None:
    """Write *data* to *pipe* once a reader has it open, then go (a thread's target)."""
    with writer(pipe, reader) as end:
        write_all(end, data)


def whoever_comes_first(_frame_locals: dict[str, Any]) -> bool:
    """Match the first thread that comes: a *matching* of :class:`Pause`."""
    return True


@posix_only("the plain file is a named pipe")
@pytest.mark.parametrize("seals", [True, False])
def test_a_daemon_start_reads_a_pipe_once(
    home: Path,  # noqa: F811
    seals: bool,
) -> None:
    """The start reads the store for the keys of an older scheme, to seal what is plain
    and to load the keys, and a tool result reads it again.  The pipe's writer writes
    once, to the first of them: no later reading waits for it again.  A home that seals
    has the text sealed and the loader in the pipe's place; one that cannot (its private
    key is open to the group) keeps the pipe, and the readings what it gave."""
    if seals:
        home.mkdir()
    else:
        a_key_open_to_the_group(home)
    plain = home / PLAIN
    os.mkfifo(plain)
    seen: list[str] = []
    with reading(load_into, seen, home) as reader:
        with writer(plain, reader) as end:
            write_all(end, PIPED.encode())
        reader.join(30)
        waits = reader.is_alive()  # at the pipe again: the end of the block lets it go
    assert not waits and seen == ["from-the-pipe", PIPED]
    if seals:
        assert stat.S_ISREG(plain.lstat().st_mode) and (home / SEALED).is_file()
        assert key_store.LOADER_TAG in plain.read_text()
    else:
        assert stat.S_ISFIFO(plain.lstat().st_mode) and not (home / SEALED).exists()


@posix_only("the plain file is a named pipe")
def test_a_pipe_that_stays_is_not_opened_again_and_the_one_in_its_place_is(
    home: Path,  # noqa: F811
) -> None:
    """Where nothing seals the text, the pipe stays in place: the next reading in this
    process has what the first one got, with no writer there.  A pipe put in its place
    is another one and is read when its writer writes, and a file there afterwards is
    read as a file: nothing a pipe gave is taken for it."""
    home.mkdir()
    plain, staged = home / PLAIN, home / "staged"
    os.mkfifo(plain)
    for piped in (PIPED, LATER):
        seen: list[str] = []
        with reading(read_twice_into, seen, home) as reader:
            with writer(plain, reader) as end:
                write_all(end, piped.encode())
            reader.join(30)
            waits = reader.is_alive()  # at the pipe again: the end of the block lets it go
        assert not waits and seen == [piped, piped]
        os.mkfifo(staged)
        os.replace(staged, plain)
    staged.write_text("export AWS_REGION=us-east-1\n")
    os.replace(staged, plain)
    assert key_store.read(home) == "export AWS_REGION=us-east-1\n"


@posix_only("the plain file is a named pipe")
def test_two_readers_that_come_to_one_pipe_both_get_all_of_its_text(
    home: Path,  # noqa: F811
) -> None:
    """One reader has found the pipe unread and is about to open it when a second reader
    and the writer come.  A pipe is read by one reader of the process at a time, and the
    next one has what that one got: both return everything the writer wrote (more than a
    pipe holds at once), and none opens the pipe for a writer that has gone."""
    home.mkdir()
    plain = home / PLAIN
    os.mkfifo(plain)
    text = "".join(f"export KEY_{number}=value-{number}\n" for number in range(8000))
    first_seen: list[str] = []
    second_seen: list[str] = []
    about_to_open = Pause(key_store._open_no_link.__code__, whoever_comes_first)
    with about_to_open, reading(read_into, first_seen, home) as first:
        assert about_to_open.paused.wait(30), "the first reader never came to open the pipe"
        with reading(read_into, second_seen, home) as second:
            wrote = threading.Thread(
                target=write_once, args=(plain, first, text.encode()), daemon=True
            )
            wrote.start()
            second.join(1)  # the second reader waits behind the first (or has read the pipe)
            about_to_open.release()
            first.join(30)
            second.join(30)
            wrote.join(30)
            waits = first.is_alive() or second.is_alive()  # the end of the blocks lets them go
    assert not waits and not wrote.is_alive()
    assert first_seen == [text] and second_seen == [text]
