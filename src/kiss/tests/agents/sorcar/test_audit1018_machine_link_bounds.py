# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: every wait of a machine link is bounded (audit 2026-10-18).

Against a "black hole" listener (accepts the TCP connection and never
answers, as a host that drops packets does), and a real remote daemon:

* a request's wait for the link's turn is bounded by its own timeout:
  one queued behind a slow request fails ``busy`` when its budget is up
  and starts no back-off;
* the handshake of a long request (an app-probe poll's 53 s) has
  ``REQUEST_TIMEOUT`` at most, so its thread is not held for the whole
  budget by a dial that cannot succeed;
* a machine found down on one link lane is reported down on the others
  without being dialled again;
* ``retire()`` does not wait for a request in flight: the request's
  read is woken and fails at once;
* ``registry_lock`` gives up on a held lock after its timeout with a
  ``MachineError`` (the callers' error text) instead of waiting forever.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core.file_lock import exclusive_file_lock
from kiss.tests.local_ws import make_test_tls
from kiss.tests.remote_daemon import RemoteDaemon, require_test_home, start_remote_daemon
from kiss.tests.server.pause import Pause, noted


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Every test starts and ends with no registered machine and no cached link."""
    require_test_home()
    mach.save_machines([])
    yield
    mach.save_machines([])


class BlackHole:
    """A machine's port that accepts connections and never answers, counting its dials."""

    def __init__(self) -> None:
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.listener.settimeout(0.2)
        self._accepted: list[tuple[socket.socket, Any]] = []
        self._changed = threading.Condition()
        self._probes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept_forever, daemon=True)

    def _accept_forever(self) -> None:
        while not self._stop.is_set():
            try:
                accepted = self.listener.accept()
            except TimeoutError:
                continue
            with self._changed:
                self._accepted.append(accepted)
                self._changed.notify_all()

    def dials(self) -> int:
        """The connections the port took so far, every one of them accepted.

        A probe connection of the test's own settles the count: the
        port accepts in order, so once the probe is accepted, so is
        every dial that came before it.  Probes are not counted.
        """
        with socket.create_connection(self.listener.getsockname(), timeout=5) as probe:
            address = probe.getsockname()
            self._probes += 1
            with self._changed:
                assert self._changed.wait_for(partial(self._took, address), 10), (
                    "the black hole did not accept a connection"
                )
                return len(self._accepted) - self._probes

    def _took(self, address: Any) -> bool:
        """Whether the connection from *address* was accepted (under ``_changed``)."""
        return any(peer == address for _, peer in self._accepted)

    def start(self) -> None:
        """Start accepting."""
        self._thread.start()

    def close(self) -> None:
        """Stop accepting and close every socket."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(5)
        for conn, _ in self._accepted:
            conn.close()
        self.listener.close()


@pytest.fixture
def black_hole(tmp_path: Path) -> Iterator[tuple[mach.Machine, BlackHole]]:
    """A registered machine whose port accepts connections and never answers.

    Its entry holds a key, as that of every machine that was added does
    (no daemon answers with this one): an entry without a key is an
    older version's, which a link enrols before it dials.
    """
    hole = BlackHole()
    machine = mach.Machine(
        name="hole", url=f"https://127.0.0.1:{hole.listener.getsockname()[1]}",
        key=machine_channel.encoded(b"the key of no daemon"),
    )
    cert = machine.cert_file()
    try:
        cert.parent.mkdir(parents=True, exist_ok=True)
        cert.write_bytes(make_test_tls(tmp_path)[0].read_bytes())
        mach.save_machines([machine])
        hole.start()
        yield machine, hole
    finally:
        hole.close()
        cert.unlink(missing_ok=True)


@pytest.fixture(scope="module")
def remote(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """A password-protected daemon with its own local CA."""
    daemon = start_remote_daemon(tmp_path_factory.mktemp("remote-home"), password="secret-1")
    yield daemon
    daemon.stop()


def _reads_its_reply(
    thread: threading.Thread, read: threading.Event, frame_locals: dict[str, Any],
) -> bool:
    """Note *thread*'s first wait for a frame, the buffer's drain aside: a Pause *matching*."""
    if threading.current_thread() is thread and frame_locals["timeout"]:
        read.set()
    return False


def test_turn_wait_and_handshake_are_bounded_by_the_timeouts(
    black_hole: tuple[mach.Machine, BlackHole],
) -> None:
    """A queued request fails ``busy`` within its timeout; a long one dials for REQUEST_TIMEOUT."""
    link = mach.link_for(black_hole[0])
    outcome: dict[str, object] = {}

    def slow_request() -> None:
        started = time.monotonic()
        try:
            link.request({"type": "ping"}, "pong", timeout=mach.REQUEST_TIMEOUT + 45)
        except mach.MachineError as exc:
            outcome["error"] = str(exc)
        outcome["elapsed"] = time.monotonic() - started

    slow = threading.Thread(target=slow_request, daemon=True)
    dialing = threading.Event()
    try:
        # The slow request is in its handshake, under the link's lock.
        with Pause(mach.MachineLink._connect.__code__, partial(noted, dialing)):
            slow.start()
            assert dialing.wait(10), "the slow request never dialled"
        probed = link._lock.acquire(timeout=0)
        if probed:
            link._lock.release()
        assert not probed, "the slow request holds the link"
        started = time.monotonic()
        with pytest.raises(mach.MachineError, match="is busy: no pong within 0.5s"):
            link.request({"type": "ping"}, "pong", timeout=0.5)
        assert time.monotonic() - started < 2.0
        # A command that has no reply to name is named itself.
        with pytest.raises(
            mach.MachineError, match="is busy: recordFileUsage not sent within 0.5s",
        ):
            link.request({"type": "recordFileUsage"}, "", timeout=0.5)
        # A busy link is not a down machine: no back-off was started.
        assert link._health.retry_at == 0.0
    finally:
        slow.join(mach.REQUEST_TIMEOUT + 10)
    assert not slow.is_alive(), "the slow request's handshake outlived REQUEST_TIMEOUT"
    assert "unreachable" in str(outcome["error"])
    elapsed = outcome["elapsed"]
    assert isinstance(elapsed, float)
    assert mach.REQUEST_TIMEOUT - 1 < elapsed < mach.REQUEST_TIMEOUT + 5


def test_lanes_share_the_back_off(black_hole: tuple[mach.Machine, BlackHole]) -> None:
    """A machine found down on one lane is reported down on another without a dial."""
    machine, hole = black_hole
    default = mach.link_for(machine)
    with pytest.raises(mach.MachineError, match="unreachable") as first:
        default.request({"type": "ping"}, "pong", timeout=1.0)
    assert default._health.retry_at > time.monotonic()
    dialled = hole.dials()
    assert dialled >= 1
    panels = mach.link_for(machine, "panels")
    assert panels is not default
    with pytest.raises(mach.MachineError) as again:
        panels.request({"type": "ping"}, "pong", timeout=1.0)
    assert hole.dials() == dialled, "the lane dialled a machine found down"
    assert str(again.value) == str(first.value)
    # The back-off is one record: clearing it on either lane dials again.
    panels._health.retry_at = 0.0
    assert default._health.retry_at == 0.0
    # A lane made after the links were retired starts afresh.
    mach.close_links()
    assert mach.link_for(machine, "panels")._health is not panels._health


def test_retire_does_not_wait_for_a_request_in_flight(remote: RemoteDaemon) -> None:
    """Retiring a link with a request in flight returns at once; the request fails at once."""
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    link = mach.link_for(machine)
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"
    outcome: dict[str, object] = {}

    def waiting_request() -> None:
        started = time.monotonic()
        try:
            link.request({"type": "ping"}, "never-sent", timeout=20.0)
        except mach.MachineError as exc:
            outcome["error"] = str(exc)
        outcome["elapsed"] = time.monotonic() - started

    waiting = threading.Thread(target=waiting_request, daemon=True)
    reading = threading.Event()
    recv = machine_channel.SealedClientConnection.recv.__code__
    try:
        # Retired only once the command went out and its reply is read.
        with Pause(recv, partial(_reads_its_reply, waiting, reading)):
            waiting.start()
            assert reading.wait(10), "the request never read its reply"
        started = time.monotonic()
        link.retire()
        assert time.monotonic() - started < 5.0
    finally:
        waiting.join(5.0)
    assert not waiting.is_alive(), "the request in flight was not woken by the retire"
    assert "registry changed" in str(outcome["error"])
    with pytest.raises(mach.MachineError, match="registry changed"):
        link.request({"type": "ping"}, "pong")


def test_registry_lock_gives_up_on_a_held_lock() -> None:
    """A held registry lock makes ``registry_lock`` fail after its timeout, not wait forever."""
    lock_path = mach.machines_file().with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(lock_path):
        started = time.monotonic()
        with pytest.raises(mach.MachineError, match="registry is busy"):
            with mach.registry_lock(timeout=0.3):
                raise AssertionError("the lock was taken while held elsewhere")
        assert 0.2 < time.monotonic() - started < 3.0
    with mach.registry_lock(timeout=0.3):
        pass
