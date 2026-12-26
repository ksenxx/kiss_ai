# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A port ``find_free_port`` handed out is handed out to no other test process for a while.

``find_free_port`` returns a random port that is free at that moment,
and its caller binds it a moment later.  The processes of a parallel
run of the suite pick from the same 12768 ports, so two of them could
be handed one port in that moment: the second server then found the
address in use (``WSS bind to 127.0.0.1:20731 failed after 5
attempts`` in a run of 98 processes).  A port handed out is therefore
leased for ``PORT_LEASE_SECONDS``: an empty file named after the port,
in a directory every test process of the user shares.

The other process of these tests is the test itself, which makes or
ages a lease file by hand: the lease is a file and nothing else, so
that is all another process does.  It does so in a lease directory of
the test's own (fixture ``ports``), never in the one the other test
processes share.
"""

from __future__ import annotations

import functools
import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import FrameType

import pytest

import kiss.tests.conftest as conftest
from kiss.core.file_lock import exclusive_file_lock, lock_exclusive
from kiss.tests.agents.sorcar.conftest import wait_for_frame
from kiss.tests.conftest import find_free_port


def _lease(port: int) -> Path:
    """The lease file of *port*."""
    return Path(conftest._port_lease_dir()) / str(port)


@pytest.fixture
def ports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[int]:
    """Two different free ports, which no lease of the test's own lease directory holds.

    ``find_free_port`` leases them in the directory every test process
    shares, where the leases stay: no other process is handed them
    while the test binds them.  The leases of ``find_free_port`` then go
    to an empty directory in *tmp_path*, where the test makes, ages and
    removes them as another process would.
    """
    found = [find_free_port(), find_free_port()]
    assert len(set(found)) == 2
    private = tmp_path / "leases"
    private.mkdir()
    monkeypatch.setattr(conftest, "_port_lease_dir", functools.partial(str, private))
    return found


def _end_lease(port: int) -> None:
    """Make the lease of *port* one that ended a second ago."""
    over = time.time() - conftest.PORT_LEASE_SECONDS - 1
    os.utime(_lease(port), (over, over))


@pytest.fixture
def picks(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """The ports ``find_free_port`` picks next, in order; random ones again once it is empty."""
    ports: list[int] = []
    randrange = conftest.random.randrange
    monkeypatch.setattr(
        conftest.random, "randrange",
        lambda *span: ports.pop(0) if ports else randrange(*span),
    )
    yield ports


def test_a_port_handed_out_is_leased_and_free() -> None:
    before = time.time()
    port = find_free_port()
    assert 20000 <= port < 32768
    assert _lease(port).stat().st_size == 0
    assert before - 2 <= _lease(port).stat().st_mtime <= time.time() + 2
    # Nobody is given the lease again while it lasts, this process included...
    assert conftest._lease_port(port) is False
    # ...and the port is the caller's to bind.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))


def test_a_port_another_process_was_handed_is_passed_over(
    ports: list[int], picks: list[int],
) -> None:
    theirs, ours = ports
    # Another process was handed the first of the two a moment ago, and
    # has not bound it yet.
    _lease(theirs).touch()
    picks[:] = [theirs, ours]
    assert find_free_port() == ours
    assert picks == []
    assert _lease(ours).exists()


def test_a_port_in_use_is_passed_over_as_before(ports: list[int], picks: list[int]) -> None:
    taken, ours = ports
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", taken))
        picks[:] = [taken, ours]
        assert find_free_port() == ours


def test_a_lease_ends_after_its_time(ports: list[int], picks: list[int]) -> None:
    port = ports[0]
    _lease(port).touch()
    # Halfway through its time the lease still holds...
    halfway = time.time() - conftest.PORT_LEASE_SECONDS / 2
    os.utime(_lease(port), (halfway, halfway))
    assert conftest._lease_port(port) is False
    # ...and once it ended the port is handed out again, under a new lease.
    _end_lease(port)
    picks[:] = [port]
    before = time.time()
    assert find_free_port() == port
    assert before - 2 <= _lease(port).stat().st_mtime <= time.time() + 2
    assert conftest._lease_port(port) is False


def _take_lease(port: int, answers: list[bool]) -> None:
    """Append what ``_lease_port(port)`` answers to *answers*: the latecomer process."""
    answers.append(conftest._lease_port(port))


def _waits_for_the_lock(frame: FrameType) -> bool:
    """Whether *frame* is ``lock_exclusive`` waiting after a probe found the lock held.

    ``lock_exclusive`` binds ``wait`` only once a probe failed.
    """
    return frame.f_code is lock_exclusive.__code__ and "wait" in frame.f_locals


@pytest.mark.parametrize("replaced", [True, False], ids=["replaced", "removed"])
def test_an_ended_lease_is_looked_at_by_one_process_at_a_time(
    ports: list[int], replaced: bool,
) -> None:
    """Two processes that both find a lease ended are not both handed its port.

    Replacing an ended lease is three steps: see that it ended, remove
    it, make a new one.  Without a lock around them a second process
    that saw the same ended lease removed the new lease of the first
    and made its own: both had the port.  The other process is played
    by this test, which holds the lock of the leases while it replaces
    the lease, as that process does (*replaced*), or removes it, as a
    cleaner of the temp directory may at any moment: a lease file that
    goes away while the lock is waited for is no error, and the port
    is taken anew.
    """
    port = ports[0]
    _lease(port).touch()
    _end_lease(port)
    answers: list[bool] = []
    late = threading.Thread(target=_take_lease, args=(port, answers))
    try:
        with exclusive_file_lock(_lease(port).parent / ".lock", timeout=10):
            late.start()
            # The latecomer found the lock held: it has neither seen nor removed anything.
            assert wait_for_frame(late, _waits_for_the_lock)
            assert answers == [] and _lease(port).exists()
            _lease(port).unlink()
            if replaced:
                _lease(port).write_text("the other's")
            released = time.time()
    finally:
        late.join(15)
    assert not late.is_alive()
    if replaced:
        # It then finds the other's new lease, and leaves it and the port alone.
        assert answers == [False]
        assert _lease(port).read_text() == "the other's"
    else:
        assert answers == [True]
        assert released - 2 <= _lease(port).stat().st_mtime <= time.time() + 2


def test_ports_are_handed_out_without_a_lease_where_none_can_be_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ports: list[int], picks: list[int],
) -> None:
    port = ports[0]
    # The directory of the leases cannot be made: its place is under a file.
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(conftest, "_port_lease_dir", lambda: str(tmp_path / "file" / "leases"))
    picks[:] = [port, port]
    assert find_free_port() == port
    assert find_free_port() == port


def test_the_leases_are_shared_by_the_test_processes_of_a_user() -> None:
    find_free_port()  # makes the directory, as the first lease of a process does
    directory = Path(conftest._port_lease_dir())
    if os.name == "posix":
        # Not the temp directory of this pytest session, which is this process's own.
        assert Path(conftest.tempfile.gettempdir()) not in (directory, *directory.parents)
        assert directory == Path(f"/tmp/kiss-test-ports-{os.getuid()}")
        assert directory.stat().st_mode & 0o777 == 0o700
    else:
        # A session on Windows makes no temp directory of its own (``_make_session_tmp_root``):
        # the one it started in is the user's, which every test process of the user is given.
        assert conftest._session_tmp_root is None
        assert directory.parent == Path(conftest._START_TMP_DIR)
