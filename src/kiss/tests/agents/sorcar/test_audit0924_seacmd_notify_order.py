# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Subscriber notifications from ``refresh_registry`` arrive in publish order.

Regression test for an audit finding: ``refresh_registry()`` used to
compare-and-swap ``_last_broadcast`` under ``_lock`` and then invoke the
subscriber callbacks with no lock held at all.  Two concurrent rescans
that published snapshots A then B could therefore deliver B's callback
before A's, leaving every subscriber (the daemon's ``seaCommands``
broadcast) with the stale list A -- and because ``_last_broadcast``
already equalled B, no later unchanged rescan ever corrected it.

The test forces exactly that interleaving with real threads and a real
``SEAS.md`` folder: a subscriber blocks the first delivery until the
second refresh has had the chance to publish, then asserts the LAST
list handed to the subscriber equals the final registry.
"""

from __future__ import annotations

import threading
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import sea_commands
from kiss.core.locked import locked_call
from kiss.tests.agents.sorcar.conftest import write_sea
from kiss.tests.agents.sorcar.test_sea_commands import _write_seas_md
from kiss.tests.server.pause import Pause

pytestmark = pytest.mark.usefixtures("sea_registry")

_STUB = "# stub SEA for tests\n"


def _notes_delivery(
    thread: threading.Thread, called: threading.Event, frame_locals: dict[str, Any]
) -> bool:
    """Note *thread* asking for the delivery lock; never hold it (a :class:`Pause` matcher)."""
    if threading.current_thread() is thread and frame_locals["fn"] is sea_commands._notify:
        called.set()
    return False


def test_concurrent_refreshes_notify_subscribers_in_publish_order(
    tmp_path: Path,
) -> None:
    """The last list a subscriber receives is the final registry.

    Interleaving forced by the test:

    1. Thread 1 rescans with only ``alpha/alpha_sea.py`` present and publishes
       snapshot A.  The subscriber records A's delivery has started and
       then blocks on ``release_first``.
    2. The test adds ``beta/beta_sea.py`` and starts thread 2, which
       publishes snapshot B (A + beta).  On the unfixed code thread 2
       delivers B immediately and returns; on the fixed code it waits
       for A's delivery to finish first.
    3. The test releases the first delivery and joins both threads.

    With the bug the subscriber sees ``[B, A]`` and ends on the stale
    list A while ``list_commands()`` reports B.  With the fix it sees
    ``[A, B]``.  The subscriber also calls back into
    :func:`list_commands` to prove the fix did not reintroduce the
    re-entrancy deadlock the module guards against.
    """
    folder = tmp_path / "seas"
    write_sea(folder, "alpha", _STUB)
    _write_seas_md([str(folder)])

    delivered: list[list[str]] = []
    first_delivery_started = threading.Event()
    release_first = threading.Event()
    errors: list[BaseException] = []
    expired: list[str] = []

    def subscriber(commands: list[str]) -> None:
        # Re-entrancy check: a subscriber may read the registry.
        sea_commands.list_commands()
        if not first_delivery_started.is_set():
            first_delivery_started.set()
            # A failsafe far beyond every budget of the test thread below;
            # recorded, since ``_notify`` swallows a subscriber's assertion.
            if not release_first.wait(timeout=120.0):
                expired.append("first delivery never released")
        delivered.append(commands)

    def run_refresh() -> None:
        try:
            sea_commands.refresh_registry()
        except BaseException as exc:  # pragma: no cover - surfaces thread failures
            errors.append(exc)

    sea_commands.subscribe(subscriber)

    first = threading.Thread(target=run_refresh, name="refresh-A")
    second = threading.Thread(target=run_refresh, name="refresh-B")
    second_delivers = threading.Event()
    first.start()
    try:
        assert first_delivery_started.wait(timeout=10.0), "snapshot A was never delivered"
        write_sea(folder, "beta", _STUB)
        # Thread 2 installs B, then asks for the delivery lock while A's
        # delivery is held: wait until it has, then give it the chance to
        # deliver B too.  Unfixed code finishes here; fixed code parks it
        # until A's delivery completes, so this join times out.
        with Pause(locked_call.__code__, partial(_notes_delivery, second, second_delivers)):
            second.start()
            assert second_delivers.wait(timeout=30.0), "refresh-B never asked to deliver B"
        assert "beta" in sea_commands.list_commands(), "snapshot B was never published"
        second.join(timeout=1.0)
    finally:
        release_first.set()
        first.join(timeout=10.0)
        if second.ident is not None:
            second.join(timeout=10.0)
    assert not first.is_alive(), "refresh-A deadlocked"
    assert not second.is_alive(), "refresh-B deadlocked"
    assert not errors, errors
    assert not expired, expired

    final = sea_commands.list_commands()
    assert "alpha" in final and "beta" in final
    # Exactly A then B: a delivery of A whose wait timed out (the
    # subscriber's assert is swallowed by ``_notify``) records nothing.
    assert len(delivered) == 2, f"deliveries were {delivered!r}"
    assert "alpha" in delivered[0] and "beta" not in delivered[0], delivered
    assert delivered[1] == final, (
        f"subscriber ended on stale snapshot {delivered[1]!r}; registry is {final!r}"
    )


def test_a_rescan_with_nothing_to_deliver_does_not_wait_for_a_slow_subscriber(
    tmp_path: Path,
) -> None:
    """A task thread resolving an unregistered name rescans (``get_command`` on a miss).

    Its snapshot is the one already broadcast, so it has nothing to
    deliver and must return at once, even while the watcher thread's
    delivery of that snapshot is still running: the daemon's subscriber
    builds the ``seaCommands`` event from history.db, which a
    write-locked database stalls for SQLite's 30 s busy timeout, and the
    publish-and-notify lock held across that delivery parked every
    rescan behind it.
    """
    folder = tmp_path / "seas"
    write_sea(folder, "alpha", _STUB)
    _write_seas_md([str(folder)])
    delivery_started = threading.Event()
    release = threading.Event()
    delivered: list[list[str]] = []

    def subscriber(commands: list[str]) -> None:
        delivery_started.set()
        assert release.wait(timeout=10.0), "the delivery was never released"
        delivered.append(commands)

    sea_commands.subscribe(subscriber)
    watcher = threading.Thread(target=sea_commands.refresh_registry, name="watcher-rescan")
    watcher.start()
    assert delivery_started.wait(timeout=10.0), "the first snapshot was never delivered"
    misses: list[Path | None] = []

    def resolve_miss() -> None:
        misses.append(sea_commands.get_command("nosuchcommand"))

    task = threading.Thread(target=resolve_miss, name="task-miss")
    task.start()
    task.join(timeout=5.0)
    try:
        assert not task.is_alive(), "the unchanged rescan waited for the subscriber"
    finally:
        release.set()
        watcher.join(timeout=10.0)
        task.join(timeout=10.0)
    assert misses == [None]
    assert delivered == [sea_commands.list_commands()]
