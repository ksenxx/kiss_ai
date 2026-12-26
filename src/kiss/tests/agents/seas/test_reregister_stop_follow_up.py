# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of a Stop of the machine check of ``/kssync`` after a machine answered
(:mod:`kiss.agents.seas.kssync.reregister`).

A machine that answers its dial is told the cards queued for it, and the machines of the
cards it took are then told its card, on dials of their own.  The tests run the check
against two real daemons in their own processes (:mod:`kiss.tests.remote_daemon`) and
stop it at two points after the first of them has taken its cards: while the dial waits
to take the cards off the queue (the test holds the lock of the hosts file, which every
registry write takes), and once it has come to tell the other machine.
"""

from __future__ import annotations

import threading
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.kssync.reregister import reregister_machines
from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core.config import machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.conftest import in_call, wait_for
from kiss.tests.remote_daemon import RemoteDaemon, held_by, start_remote_daemon
from kiss.tests.server.pause import Pause

# The tests start with no registered machine (conftest ``empty_machines``).
pytestmark = pytest.mark.usefixtures("empty_machines")

PASSWORD = "pw"


def _stopped_run(ended_with: list[BaseException]) -> None:
    """Call the tool on a thread standing in for the task thread; keep how it ended."""
    try:
        reregister_machines()
    except BaseException as exc:  # noqa: BLE001 - the injected Stop is a KeyboardInterrupt
        ended_with.append(exc)


def _in(function: str, dials: list[threading.Thread]) -> bool:
    """Whether a thread is inside a call of *function* of ``machines.py``; *dials* gets it."""
    dials[:] = [thread for thread in threading.enumerate() if in_call(thread, function)]
    return bool(dials)


def _every_call(_entered: dict[str, Any]) -> bool:
    """Hold whichever call enters: a *matching* of :class:`Pause`."""
    return True


def _keys_held_by(daemon: RemoteDaemon) -> set[str]:
    """The keys of the machines that *daemon* has registered."""
    return {entry["key"] for entry in held_by(daemon)}


@pytest.mark.parametrize("stopped_in", ["save_machines", "_present"])
def test_a_stop_calls_off_what_follows_the_dial_of_a_machine_that_took_its_cards(
    tmp_path: Path, request: pytest.FixtureRequest, stopped_in: str,
) -> None:
    """A dial that a Stop left under way dials no other machine once the tool has ended.

    ``near`` has the card of ``far`` queued and takes it when it answers its dial.  The
    dial then takes the card off the queue (``save_machines``, which waits for the hosts
    lock the test holds) and comes to tell ``far`` the card of ``near`` (``_present``,
    where the test holds it).  A Stop at either point ends the tool without waiting for
    that dial, which went on once it was let go: it dialled ``far`` and told it the card
    of ``near``, after the tool had ended.  The Stop calls that off: a write under way
    finishes, and ``far`` is not dialled.
    """
    near = start_remote_daemon(tmp_path / "near", password=PASSWORD)
    request.addfinalizer(near.stop)
    far = start_remote_daemon(tmp_path / "far", password=PASSWORD)
    request.addfinalizer(far.stop)
    this_machine = machine_channel.encoded(mach.own_key().public)
    # ``far`` is added while no other machine is registered here, so it is not told of ``near``.
    near_entry = mach.add_and_introduce("near", near.url, PASSWORD).machine
    mach.save_machines([])
    far_entry = mach.add_and_introduce("far", far.url, PASSWORD).machine
    mach.save_machines([near_entry, far_entry], {near_entry.key: [mach.card_of(far_entry)]})
    assert _keys_held_by(near) == {this_machine} == _keys_held_by(far)
    hosts_lock = (machine_home() / mach.HOSTS_FILE).with_suffix(".lock")
    ended_with: list[BaseException] = []
    tool = threading.Thread(target=_stopped_run, args=(ended_with,), daemon=True)
    dials: list[threading.Thread] = []
    held: AbstractContextManager[Any] = (
        exclusive_file_lock(hosts_lock) if stopped_in == "save_machines"
        else Pause(mach._present.__code__, _every_call)
    )
    try:
        with held:
            tool.start()
            assert wait_for(partial(_in, stopped_in, dials), 60)
            assert _keys_held_by(near) == {this_machine, far_entry.key}
            inject_async_exception(tool.ident or 0, KeyboardInterrupt)
            # The dial waits mach.HOSTS_LOCK_TIMEOUT seconds for the lock: the tool ends first.
            tool.join(mach.HOSTS_LOCK_TIMEOUT / 2)
            assert not tool.is_alive() and isinstance(ended_with[0], KeyboardInterrupt)
        [dial] = dials
        dial.join(60)
        assert not dial.is_alive(), "the dial that the Stop gave up never ended"
        # The write that was under way finished: the card that ``near`` took left the queue.
        assert mach.queued_introductions() == {}
        assert _keys_held_by(far) == {this_machine}, "the dial told far a card after the Stop"
    finally:
        for thread in (tool, *dials):
            if thread.ident is not None:
                thread.join(60)
        for entry in (near_entry, far_entry):
            entry.cert_file().unlink(missing_ok=True)  # the pin of its registration
