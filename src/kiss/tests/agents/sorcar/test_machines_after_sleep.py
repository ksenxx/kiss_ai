# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: machine links after the host slept, and the growing back-off.

A laptop back from sleep found its registered machines "unreachable"
for a minute or two: every cached socket to a remote daemon was dead
(the daemon closed it when its pings went unanswered), a request hung
on it for its whole budget, the failure backed the machine off for a
flat 30 s, and the MACHINES subpanel cached the red rows for 60 s.

* a first failure backs the machine off for ``FIRST_BACKOFF`` seconds,
  doubling with every failure in a row up to ``DOWN_BACKOFF``; a success
  starts the ladder over; a rejected password or a refused key waits
  ``DOWN_BACKOFF`` from the first failure;
* a sleep (the wall clock ran ahead of the monotonic one by
  ``SLEEP_GAP`` or more) is noticed by the next request and by the
  watchdog's ``forget_after_sleep``: the cached socket is shut down,
  the back-off a poll during the sleep left is cleared, and the request
  answers over a fresh socket.

The sleep itself is staged by moving the detector's last wall-clock
stamp back: the host cannot be put to sleep from a test.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core.locked import locked_call
from kiss.tests.remote_daemon import RemoteDaemon, require_test_home, start_remote_daemon
from kiss.tests.server.pause import LineStep

#: The key of a daemon that is gone: an entry without a key is an older
#: version's, which a link enrols before it dials.
GONE_KEY = machine_channel.encoded(b"the key of a daemon that is gone")


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Every test starts and ends with no registered machine, no cached link, no sleep."""
    require_test_home()
    mach.save_machines([])
    mach.forget_after_sleep()
    yield
    mach.save_machines([])


@pytest.fixture(scope="module")
def remote(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """A password-protected daemon with its own local CA."""
    daemon = start_remote_daemon(
        tmp_path_factory.mktemp("remote-home"), password="secret-1",
        seed=[{"chat_id": "r", "task": "remote alpha"}],
    )
    yield daemon
    daemon.stop()


def _closed_port() -> int:
    """Return a loopback port nothing listens on (a dial is refused at once)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _stage_sleep(seconds: float) -> None:
    """Make the next ``forget_after_sleep`` see the wall clock *seconds* ahead of the monotonic."""
    wall, mono = mach._clocks
    mach._clocks = (wall - seconds, mono)


def _assert_closed(ws: ClientConnection) -> None:
    """Fail unless *ws* is closed (frames the daemon pushed before the close are read past)."""
    deadline = time.monotonic() + 5.0
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            ws.recv(timeout=remaining)
        except ConnectionClosed:
            return
        except TimeoutError:
            break
    raise AssertionError("the socket is still open")


def _back_off(link: mach.MachineLink) -> float:
    """Seconds *link* waits before dialling again, as of now."""
    return link._health.retry_at - time.monotonic()


def _backs_off(health: mach.LinkHealth, seconds: float, since: float) -> bool:
    """Whether the back-off of *health* is one of *seconds* that started after *since*."""
    return since + seconds <= health.retry_at <= time.monotonic() + seconds


def _fail_once(link: mach.MachineLink) -> str:
    """Make one request fail on *link* (its back-off cleared first) and return the error."""
    link._health.retry_at = 0.0
    with pytest.raises(mach.MachineError) as failure:
        link.request({"type": "ping"}, "pong", timeout=2.0)
    return str(failure.value)


def test_the_back_off_grows_with_the_failures_in_a_row(remote: RemoteDaemon) -> None:
    """5, 10, 20, 30, 30 s after failures in a row; a success starts over; a refusal: 30 s."""
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    gone = mach.Machine("gone", f"https://127.0.0.1:{_closed_port()}", key=GONE_KEY)
    gone.cert_file().write_bytes(machine.cert_file().read_bytes())
    mach.save_machines([machine, gone])
    link = mach.link_for(gone)
    for seconds in (5, 10, 20, 30, 30):
        since = time.monotonic()
        assert "unreachable" in _fail_once(link)
        assert _backs_off(link._health, seconds, since), (seconds, link._health)
    assert link._health.failures == 5
    # A machine down for days: the ladder stays at the top (the
    # doubling is capped, so the count never overflows the power).
    since = time.monotonic()
    for _ in range(1030):
        link._fail("still down")
    assert link._health.failures == 1035
    assert _backs_off(link._health, 30, since)
    since = time.monotonic()
    assert "unreachable" in _fail_once(link)
    assert _backs_off(link._health, 30, since)
    # The other lanes share the ladder: their failure counts here too.
    assert "unreachable" in _fail_once(mach.link_for(gone, "panels"))
    assert link._health.failures == 1037

    # A machine that answers starts its ladder over.
    box = mach.link_for(machine)
    # The request's timeout also bounds the connect: 0.3 s let a TLS
    # handshake on a loaded full-suite host time out ("unreachable").
    since = time.monotonic()
    with pytest.raises(mach.MachineError, match="did not answer"):
        box.request({"type": "ping"}, "never-sent", timeout=2.0)
    assert _backs_off(box._health, 5, since) and box._health.failures == 1
    box._health.retry_at = 0.0
    assert box.request({"type": "ping"}, "pong")["type"] == "pong"
    assert box._health.failures == 0

    # A refused key is not tried again sooner: the remote daemon locks
    # an address out after a few refused sign-ins in a row.  The daemon
    # forgot this machine when it was removed here; the entry is put
    # back as it was, with its pin.
    pin = machine.cert_file().read_bytes()
    assert mach.remove_and_tell("box") is not None
    machine.cert_file().write_bytes(pin)
    mach.save_machines([machine])
    since = time.monotonic()
    assert "refused the link" in _fail_once(mach.link_for(machine))
    assert _backs_off(mach.link_for(machine)._health, 30, since)

    # Nor is a rejected password: the one an older version stored for
    # the machine, which the link enrols with at its first dial.
    wrong = mach.Machine("box", remote.url, password="not-it")
    mach.save_machines([wrong])
    since = time.monotonic()
    assert "rejected the password" in _fail_once(mach.link_for(wrong))
    assert _backs_off(mach.link_for(wrong)._health, 30, since)


def _fails_beside(link: mach.MachineLink, other: Callable[[], object], step: int) -> bool:
    """Fail *link* once, held before line *step* of the failure while *other* runs.

    *other* is what another lane does to the back-off record that the
    two share.  One that waits for the record goes on once the
    failure does.

    Returns:
        Whether the failure got as far as that line.
    """
    held = LineStep(step)
    failing = threading.Thread(target=held.run, args=(partial(link._fail, "the lane is down"),))
    beside = threading.Thread(target=other)
    failing.start()
    assert held.held.wait(30), "the failure neither reached the line nor ended"
    beside.start()
    beside.join(0.1)
    held.release()
    failing.join(30)
    beside.join(30)
    assert not failing.is_alive() and not beside.is_alive()
    return held.reached


def test_two_lanes_change_the_back_off_one_after_the_other() -> None:
    """A failure on one lane beside a failure or a reset on another: one of them, then the other.

    The lanes of a machine share its back-off record and have a lock
    each.  A failure counted itself, worked its back-off out and
    stored it in steps of their own: the second of two failures at
    once was given the 5 s of a first one, and a reset that landed in
    between (the host woke up) left a back-off under way with no
    failure counted.  The other lane's step lands before each line of
    the failure in turn.
    """
    gone = mach.Machine("gone", f"https://127.0.0.1:{_closed_port()}", key=GONE_KEY)
    mach.save_machines([gone])
    first, second = mach.link_for(gone), mach.link_for(gone, "panels")
    health = first._health
    assert second._health is health
    step = 0
    while True:
        health.reset()
        since = time.monotonic()
        if not _fails_beside(first, partial(second._fail, "the other lane is down"), step):
            break
        assert health.failures == 2 and _backs_off(health, 10.0, since), (step, health)
        health.reset()
        since = time.monotonic()
        _fails_beside(first, mach.forget_connections, step)
        assert (health.failures, health.retry_at) == (0, 0.0) or (
            health.failures == 1 and _backs_off(health, 5.0, since)
        ), (step, health)
        step += 1
    assert step, "the failure was never held"


@pytest.mark.parametrize("woken", [True, False])
def test_a_failure_that_follows_the_end_of_a_back_off_stays(woken: bool) -> None:
    """The back-off of a machine ends once for its lanes: a failure after that is a new one.

    The record that the lanes share was reset for each of them, when
    the host woke up and when the machine named this one again.  A
    lane that found the back-off over after the first reset, dialled
    and failed, had its failure forgotten by the second.  The failure
    lands before each line of the reset in turn.
    """
    gone = mach.Machine("gone", f"https://127.0.0.1:{_closed_port()}", key=GONE_KEY)
    mach.save_machines([gone])
    first, second = mach.link_for(gone), mach.link_for(gone, "panels")
    health = first._health
    named_again = partial(locked_call, mach._links_lock, mach._dial_anew, mach._registration(gone))
    step = 0
    while True:
        health.reset()
        first._fail("the machine is down")
        held = LineStep(step)
        ending = threading.Thread(
            target=held.run, args=(mach.forget_connections if woken else named_again,),
        )
        failing = threading.Thread(target=second._fail, args=("the machine is down again",))
        ending.start()
        assert held.held.wait(30), "the reset neither reached the line nor ended"
        # The back-off is over, or the reset holds the record: the failure follows it.
        over = health.failures == 0 or not mach._health_lock.acquire(blocking=False)
        if not over:
            mach._health_lock.release()
        since = time.monotonic()
        failing.start()
        failing.join(0.1 if over else 30)
        held.release()
        ending.join(30)
        failing.join(30)
        assert not ending.is_alive() and not failing.is_alive()
        if over:
            assert health.failures == 1 and _backs_off(health, 5.0, since), (step, health)
        else:
            assert (health.failures, health.retry_at) == (0, 0.0), (step, health)
        if not held.reached:
            break
        step += 1
    assert step, "the reset was never held"


def test_a_batch_that_names_a_machine_twice_ends_its_back_off_once() -> None:
    """Two cards of one machine in a batch of introductions end its back-off once.

    Each card of a registered machine ended the back-off of its links
    in a step of its own: a lane that failed after the first card's
    reset had the failure forgotten by the second card's, though no
    card had arrived since.  The failure lands before each line of
    the registration in turn.
    """
    gone = mach.Machine("gone", f"https://127.0.0.1:{_closed_port()}", key=GONE_KEY)
    mach.save_machines([gone])
    first, second = mach.link_for(gone), mach.link_for(gone, "panels")
    health = first._health
    batch = partial(mach.register_cards, [mach.card_of(gone)] * 2)
    step = 0
    while True:
        health.reset()
        first._fail("the machine is down")
        held = LineStep(step, mach.register_cards.__code__)
        naming = threading.Thread(target=held.run, args=(batch,))
        naming.start()
        assert held.held.wait(30), "the registration neither reached the line nor ended"
        over = health.failures == 0  # the batch has ended the back-off: a failure is a new one
        since = time.monotonic()
        if over:
            second._fail("the machine is down again")
        held.release()
        naming.join(30)
        assert not naming.is_alive()
        if over:
            assert health.failures == 1 and _backs_off(health, 5.0, since), (step, health)
        else:
            assert (health.failures, health.retry_at) == (0, 0.0), (step, health)
        if not held.reached:
            break
        step += 1
    assert step, "the registration was never held"


def test_a_sleep_drops_the_cached_socket_and_the_back_off(remote: RemoteDaemon) -> None:
    """The first request after a sleep answers over a fresh socket, back-off or not."""
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    link = mach.link_for(machine)
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"
    kept = link._ws
    assert kept is not None
    # A poll during the sleep failed and backed the machine off on
    # another lane (the record is shared).  The lane has no socket yet,
    # and the request's timeout also bounds its connect: 0.3 s let the
    # handshake on a loaded full-suite host time out instead ("did not
    # complete the handshake").
    panels = mach.link_for(machine, "panels")
    with pytest.raises(mach.MachineError, match="did not answer"):
        panels.request({"type": "ping"}, "never-sent", timeout=2.0)
    assert _back_off(link) > 0

    # Less than SLEEP_GAP is no sleep: the socket and the back-off stay.
    _stage_sleep(mach.SLEEP_GAP - 1)
    assert mach.forget_after_sleep() == 0.0
    assert link._ws is kept and _back_off(link) > 0

    _stage_sleep(100.0)
    started = time.monotonic()
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"
    assert time.monotonic() - started < mach.REQUEST_TIMEOUT
    assert link._ws is not None and link._ws is not kept
    _assert_closed(kept)
    assert link._health.failures == 0 and _back_off(link) <= 0
    # The next check sees no new sleep.
    assert mach.forget_after_sleep() == 0.0


def test_the_watchdog_check_abandons_the_sockets_before_a_request(remote: RemoteDaemon) -> None:
    """``forget_after_sleep`` (the watchdog's call) shuts every cached socket down at once."""
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    links = [mach.link_for(machine), mach.link_for(machine, "panels")]
    sockets = []
    for link in links:
        assert link.request({"type": "ping"}, "pong")["type"] == "pong"
        sockets.append(link._ws)
    _stage_sleep(100.0)
    started = time.monotonic()
    assert mach.forget_after_sleep() > 90.0
    # No close handshake was waited for on either socket.
    assert time.monotonic() - started < 1.0
    for ws in sockets:
        assert ws is not None
        _assert_closed(ws)
    for link in links:
        assert link.request({"type": "ping"}, "pong")["type"] == "pong"
        assert link._ws not in sockets
