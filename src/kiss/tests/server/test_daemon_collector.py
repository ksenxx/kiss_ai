# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the daemon does about the cyclic garbage collector and the threads of its process.

``web_server.settle_heap`` is called by the daemon's entry point
(``web_server.main``) before it serves, a ``heap_keeper.HeapKeeper``
keeps the collections short from then on, and a stored transcript is
read with the collector off (``server._collector_paused``).  All of
them change the collector of the whole process, so each is run here in
a process of its own, with a home of its own.  The pytest process has
no keeper: what a pause leaves of its collector, and the interpreter's
switch interval while a daemon serves in it, are checked there.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import persistence as th
from kiss.core.user_config import save_config
from kiss.server import server, web_server
from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.conftest import find_free_port, redirect_persistence, restore_persistence
from kiss.tests.server.test_blocking_start_releases_port import (
    _make_server,
    _run_start,
    _stop_thread,
    _wait_until_up,
)

_SETTLE = """
import gc
import threading
import weakref

from kiss.server import heap_keeper, web_server


class Node:
    pass


def cycle():
    one, other = Node(), Node()
    one.other, other.other = other, one
    return weakref.ref(one)


def note(phase, info):
    if phase == "stop":
        ended.append((info["generation"], info["duration"]))


gc.disable()  # nothing is collected but by the calls below
before = cycle()
held = [Node() for _ in range(1000)]
tracked = len(gc.get_objects())
young = gc.get_threshold()[0]
assert gc.get_freeze_count() == 0 and heap_keeper.installed() is None

web_server.settle_heap()

assert before() is None, "the garbage of before is collected, not kept for good"
frozen = gc.get_freeze_count()
assert frozen > tracked // 2, (frozen, tracked)  # the rest was garbage of the imports
assert len(gc.get_objects()) < 1000, "a collection walks nothing of before"
assert len(held) == 1000 and all(type(node) is Node for node in held)
assert gc.get_threshold() == (young, 5, 1), "the older generations are collected sooner"
keeper, ended = heap_keeper.installed(), []
assert isinstance(keeper, heap_keeper.HeapKeeper), "a keeper watches the collections from now on"
gc.callbacks.append(note)

after = cycle()
assert gc.collect() >= 2, "what is made since is collected as ever"
assert after() is None
slow = [took for generation, took in ended if generation == 2 and took >= keeper.slow_s]
assert keeper.freezes == 1 + len(slow), "the settlement, and no full collection that was quick"
assert slow or gc.get_freeze_count() == frozen

# Unasked too: garbage beside a heap that grows, which makes a full collection worth it.
gc.enable()
ended.clear()
unasked, grown = cycle(), []
while len({generation for generation, _ in ended}) < 3 and len(grown) < 1_000_000:
    grown.append(Node())
    cycle()
assert unasked() is None, "garbage is collected without anybody's call"
assert len(grown) < 1_000_000, "all three generations are collected as ever"

web_server.settle_heap()
assert heap_keeper.installed() is keeper, "a process settled twice keeps its one keeper"
assert sum(thread.name == "heap-keeper" for thread in threading.enumerate()) == 1
print("settled")
"""

_PAUSE = """
import gc
import sys
import threading
import time

from kiss.agents.sorcar import persistence as th
from kiss.server import server


def stored_chat(steps):
    task_id, _ = th._add_task(f"a finished chat of {steps} steps")
    for step in range(steps):
        th._queue_chat_event({"type": "tool_call", "name": "Bash", "callId": step}, task_id)
        th._queue_chat_event({"type": "tool_result", "content": f"output {step}"}, task_id)
    th._flush_chat_events(task_id)
    th._save_task_result("<p>done</p>", task_id=task_id, success=True)
    return server._task_row(task_id)


def note(phase, info):
    if phase == "start":
        started.append(info["generation"])


long_chat, short_chat = stored_chat(60_000), stored_chat(1)
started = []
gc.callbacks.append(note)

# A transcript of 120,000 rows: read without the pause, the collector
# starts dozens of times (once per 2,000 objects that outlive it).
gc.collect()
started.clear()
events = server._stored_replay_events(long_chat, lazy=False, live=False)
assert len(events) >= 120_000, len(events)
assert len(started) < 5, started  # the one that follows the pause, at most
assert gc.isenabled(), "the collector is back on after the read"
del events

# A read that overlaps another leaves the collector off until the last one ends.
sys.setswitchinterval(0.0005)
reader = threading.Thread(target=server._stored_replay_events, args=(long_chat, False, False))
reader.start()
deadline = time.monotonic() + 60
while gc.isenabled() and time.monotonic() < deadline:
    time.sleep(0.0002)
assert not gc.isenabled(), "the long read holds the collector off"
server._stored_replay_events(short_chat, lazy=False, live=False)
assert reader.is_alive(), "the short read ended inside the long one"
assert not gc.isenabled(), "the long read still holds the collector off"
reader.join()
assert gc.isenabled(), "the last read to end turned the collector on again"

# A collector that was off is left off.
gc.disable()
server._stored_replay_events(short_chat, lazy=False, live=False)
assert not gc.isenabled()
assert gc.get_freeze_count() == 0, "a process without a keeper freezes nothing"
print("paused")
"""

_KEEPER = """
import gc
import weakref

from kiss.server import heap_keeper


class Node:
    pass


def ring(size):
    nodes = [Node() for _ in range(size)]
    for node, other in zip(nodes, nodes[1:] + nodes[:1]):
        node.other = other
    return nodes


gc.collect()
ring(3000)
garbage = gc.collect()  # what a collection finds of a ring nobody holds
keeper = heap_keeper.HeapKeeper(slow_s=0)
keeper.install()
assert heap_keeper.installed() is keeper
held = ring(3000)
dies = weakref.ref(held[0])

gc.collect(0)
gc.collect(1)
assert (gc.get_freeze_count(), keeper.freezes) == (0, 0), "young collections freeze nothing"
gc.collect()
frozen = gc.get_freeze_count()
assert frozen > 3000 and keeper.freezes == 1, "the survivors of a full collection are frozen"
assert len(gc.get_objects()) < 100, "the next collection walks only what is made since"
assert gc.isenabled()

del held
assert gc.collect() == 0 and dies() is not None, "a ring that died frozen waits for the sweep"
freezes = keeper.freezes
assert keeper.sweep() == garbage >= 3000, "the sweep returns the unreachable objects it found"
assert dies() is None and keeper.sweeps == 1
assert keeper.freezes == freezes, "the collections of a sweep are not followed by a freeze"
assert 0 < gc.get_freeze_count() < frozen, "the survivors are frozen again"
assert len(gc.get_objects()) < 100 and gc.isenabled()
print("kept")
"""

_WATCH = """
import gc
import threading
import time
import weakref

from kiss.server import heap_keeper


class Node:
    pass


def note_the_sweep(frame, event, arg):
    # The watcher enters ``sweep``: the moment is the watcher's own, whenever this thread runs.
    if event == "call" and frame.f_code is heap_keeper.HeapKeeper.sweep.__code__:
        began.append(time.monotonic())


def frozen_ring():
    node = Node()
    node.itself = node
    gc.collect()  # with ``slow_s=0`` a freeze: the ring is frozen alive
    return node


def sweeps_now():
    with heap_keeper.collector_switch:  # no sweep is under way
        return keeper.sweeps


def swept(times):
    deadline = time.monotonic() + 60
    while keeper.sweeps < times and time.monotonic() < deadline:
        time.sleep(0.01)
    return keeper.sweeps >= times


def freed(ring):
    deadline = time.monotonic() + 60
    while ring() is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    return ring() is None


began = []
threading.settrace(note_the_sweep)
gc.collect()
gc.freeze()
keeper = heap_keeper.HeapKeeper(slow_s=0, sweep_every_s=1.0, poll_s=0.02, overdue_s=3600)
keeper.install()

time.sleep(1.5)  # seventy-five looks of the watcher
assert keeper.sweeps == 0, "a process that froze nothing is not swept"
node = frozen_ring()
lost = weakref.ref(node)
del node  # it dies frozen, one object, which no count of frozen objects would notice
assert freed(lost), "an idle process is swept once something was frozen"
assert gc.isenabled()

assert swept(3)
assert all(later - earlier >= 0.999 for earlier, later in zip(began, began[1:])), (
    "the next sweep is ``sweep_every_s`` after the last at the earliest", began
)

with heap_keeper.collector_switch:  # as a transcript read switches it: no sweep is under way
    gc.disable()
    held_off = keeper.sweeps
time.sleep(1.5)
assert keeper.sweeps == held_off, "a collector somebody holds off is not interrupted"
gc.enable()
assert swept(held_off + 1) and gc.isenabled(), "the sweep comes once the collector is back"

node = frozen_ring()
late = weakref.ref(node)
assert swept(sweeps_now() + 1) and late() is not None  # a sweep left it frozen;
del node  # it dies frozen, and nothing is frozen after it
assert freed(late), "what dies frozen after a sweep is freed by the next one"
print("watched")
"""

_ARMED = """
import time
import weakref

from kiss.server import heap_keeper, web_server


class Node:
    pass


# No collection is slow for this keeper: it freezes only what it is asked to.
keeper = heap_keeper.HeapKeeper(slow_s=3600, sweep_every_s=0.2, poll_s=0.02, overdue_s=0).install()
node = Node()
node.itself = node
lost = weakref.ref(node)
web_server.settle_heap()  # the ring is frozen alive,
del node  # dies frozen, and the process freezes nothing after its settlement
deadline = time.monotonic() + 60
while lost() is not None and time.monotonic() < deadline:
    time.sleep(0.01)
assert lost() is None, "what dies frozen at the settlement is swept as well"
print("armed")
"""

_RACE = """
import gc
import sys
import threading
import time

from kiss.server import heap_keeper, server


def hold_the_sweep(frame, event, arg):
    # The watcher enters ``sweep``: its look at the collector's switch is behind it.
    if event != "call" or frame.f_code is not heap_keeper.HeapKeeper.sweep.__code__:
        return
    if heap_keeper.collector_switch.acquire(blocking=False):
        heap_keeper.collector_switch.release()
        wrong.append("the watcher sweeps without the switch")
    sweeping.set()
    if not pausing.wait(60):  # the reader is in the first step of its pause, at the switch,
        wrong.append("the reader did not come to pause while the watcher was held")
    paused.wait(2)  # and a pause that can begin now, begins


def tell_the_pause(frame, event, arg):
    # The reader enters the pause: the next thing it does is to take the switch.
    if event == "call" and frame.f_code is server._collector_paused.__wrapped__.__code__:
        pausing.set()


def note(phase, info):
    if phase == "start" and not gc.isenabled():
        in_a_pause.append(info["generation"])


sweeping, pausing, paused = threading.Event(), threading.Event(), threading.Event()
in_a_pause, wrong = [], []
threading.settrace(hold_the_sweep)
gc.callbacks.append(note)
keeper = heap_keeper.HeapKeeper(sweep_every_s=0, poll_s=0.01, overdue_s=0)
keeper.install()
keeper.freeze()
assert sweeping.wait(60), "the watcher sweeps what was frozen"
sys.settrace(tell_the_pause)
with server._collector_paused():
    paused.set()
    deadline = time.monotonic() + 60
    while not keeper.sweeps and time.monotonic() < deadline:
        time.sleep(0.01)
sys.settrace(None)
assert not wrong, wrong
assert keeper.sweeps and not in_a_pause, "a sweep and a pause wait for one another"
print("raced")
"""

_AT_ONCE = """
import gc
import threading

from kiss.server import heap_keeper, web_server


def settle():
    together.wait()
    web_server.settle_heap()


together = threading.Barrier(2)
settlers = [threading.Thread(target=settle) for _ in range(2)]
for settler in settlers:
    settler.start()
for settler in settlers:
    settler.join()
watchers = sum(thread.name == "heap-keeper" for thread in threading.enumerate())
watched = sum(
    isinstance(getattr(callback, "__self__", None), heap_keeper.HeapKeeper)
    for callback in gc.callbacks
)
assert (watchers, watched) == (1, 1), (watchers, watched)
print("one keeper")
"""

_BUSY = """
import gc
import sys
import threading
import time

from kiss.server import heap_keeper


def burn():
    while not swept.is_set():
        pass


overdue, late = float(sys.argv[1]), float(sys.argv[2])
swept = threading.Event()
threading.Thread(target=burn, daemon=True).start()
gc.collect()
gc.freeze()
keeper = heap_keeper.HeapKeeper(slow_s=0, sweep_every_s=0, poll_s=0.2, overdue_s=overdue)
installed = time.monotonic()
keeper.install()
time.sleep(late)
gc.collect()  # with ``slow_s=0`` a freeze
frozen = time.monotonic()
while keeper.sweeps == 0 and time.monotonic() < frozen + 60:
    time.sleep(0.005)
ended = time.monotonic()
swept.set()
assert keeper.sweeps == 1 and gc.isenabled(), "a process that never idles is swept all the same"
print(ended - installed, ended - frozen)
"""

_FROZEN = """
import gc
import weakref

from kiss.agents.sorcar import persistence as th
from kiss.server import heap_keeper, server, web_server


class Step:
    pass


def note(phase, info):
    if phase == "stop" and info["generation"] == 2 and info["duration"] >= keeper.slow_s:
        slow.append(info["duration"])


task_id, _ = th._add_task("a finished chat of 5,000 steps")
for step in range(5000):
    th._queue_chat_event({"type": "tool_result", "content": f"output {step}"}, task_id)
th._flush_chat_events(task_id)
th._save_task_result("<p>done</p>", task_id=task_id, success=True)
chat = server._task_row(task_id)

web_server.settle_heap()
keeper, slow = heap_keeper.installed(), []
gc.callbacks.append(note)
frozen = gc.get_freeze_count()
assert gc.isenabled() and frozen > 0, "a settled process has its collector on"

with server._collector_paused():
    steps = [Step() for _ in range(10_000)]
grown = gc.get_freeze_count() - frozen
assert gc.isenabled() and 10_000 <= grown < 12_000, grown
# The keeper's first freeze was the settlement.
assert keeper.freezes - len(slow) == 2, "what a pause made is frozen when the collector is back"
last = weakref.ref(steps[-1])
del steps
assert last() is None and gc.get_freeze_count() - frozen < 1000, "reference counts free it"

events = server._stored_replay_events(chat, lazy=False, live=False)
assert gc.isenabled() and keeper.freezes - len(slow) == 3
assert gc.get_freeze_count() - frozen >= len(events) >= 5000, "a transcript is frozen, not walked"
del events
assert gc.get_freeze_count() - frozen < 1000

ring = [Step(), Step()]
ring[0].other, ring[1].other = ring[1], ring[0]
dead = weakref.ref(ring[0])
del ring  # garbage that waits for its collection
with server._collector_paused():
    pass
assert dead() is None, "garbage that waited when a read began is collected, not frozen with it"
print("frozen")
"""


def _run(script: str, home: Path, *args: str) -> str:
    """The output of *script*, run by this interpreter on *args* with *home* as ``KISS_HOME``."""
    done = subprocess.run(
        [sys.executable, "-c", script, *args], capture_output=True, text=True, timeout=300,
        env={**os.environ, "KISS_HOME": str(home)},
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _busy_sweep(home: Path, overdue: float, late: float) -> list[float]:
    """Seconds a process that never idles is swept after its keeper's install and after a freeze.

    The freeze is made *late* seconds after the install, and the
    keeper's sweep may wait *overdue* seconds for an idle moment.
    """
    return [float(seconds) for seconds in _run(_BUSY, home, str(overdue), str(late)).split()]


async def _interval_when_serving(daemon: web_server.RemoteAccessServer, before: float) -> float:
    """The interpreter's switch interval while *daemon* serves, started when it was *before*."""
    sys.setswitchinterval(before)
    await daemon.start_async()
    try:
        return sys.getswitchinterval()
    finally:
        await daemon.stop_async()


async def _replayed(
    daemon: web_server.RemoteAccessServer, chat_id: str, task_id: str,
) -> list[dict[str, Any]]:
    """The events *daemon*, started for it, sends a viewer that resumes the stored chat."""
    await daemon.start_async()
    try:
        reader, writer = await open_local_connection(daemon)
        resume = {"type": "resumeSession", "chatId": chat_id, "taskId": task_id, "tabId": "viewer"}
        writer.write(json.dumps(resume).encode() + b"\n")
        await writer.drain()
        while True:
            frame = json.loads(await asyncio.wait_for(reader.readline(), 60))
            if frame.get("type") == "task_events" and frame.get("task_id") == task_id:
                writer.close()
                return list(frame["events"])
    finally:
        await daemon.stop_async()


def test_settled_heap_is_not_walked_again_and_new_garbage_is_still_collected(
    tmp_path: Path,
) -> None:
    assert _run(_SETTLE, tmp_path) == "settled"


def test_no_collection_starts_while_a_stored_transcript_is_read(tmp_path: Path) -> None:
    assert _run(_PAUSE, tmp_path) == "paused"


def test_survivors_of_a_full_collection_are_frozen_and_a_sweep_frees_what_died_frozen(
    tmp_path: Path,
) -> None:
    """With ``slow_s=0`` every full collection counts as slow; the young ones never freeze."""
    assert _run(_KEEPER, tmp_path) == "kept"


def test_watcher_sweeps_an_idle_process_some_time_after_something_was_frozen(
    tmp_path: Path,
) -> None:
    """Not before a freeze, not twice within ``sweep_every_s``, not with the collector held off.

    What died frozen is one object here: the sweeps are brought on by
    the first freeze and the clock, whatever the number of frozen
    objects, and go on when nothing more is frozen.
    """
    assert _run(_WATCH, tmp_path) == "watched"


def test_no_sweep_begins_in_a_pause_that_began_after_the_watchers_look(tmp_path: Path) -> None:
    """The watcher is held as it enters its sweep, where a pause slipped in between."""
    assert _run(_RACE, tmp_path) == "raced"


def test_two_threads_that_settle_a_process_at_once_leave_it_one_keeper(tmp_path: Path) -> None:
    assert _run(_AT_ONCE, tmp_path) == "one keeper"


def test_settlement_is_the_keepers_first_freeze_so_what_dies_of_it_is_swept(tmp_path: Path) -> None:
    """The keeper is told of no other freeze: the settlement alone brings its sweeps on."""
    assert _run(_ARMED, tmp_path) == "armed"


def test_watcher_sweeps_a_busy_process_once_its_sweep_is_overdue(tmp_path: Path) -> None:
    """A thread burns CPU from before the install; the sweep comes ``overdue_s`` after it."""
    since_install, _ = _busy_sweep(tmp_path, overdue=1.0, late=0.0)
    assert since_install >= 1.0, "the sweep waited for an idle moment as long as it may"


def test_a_sweep_wanted_late_by_a_busy_process_waits_for_an_idle_moment_too(
    tmp_path: Path,
) -> None:
    """A freeze made later than ``overdue_s`` after the install is not swept at the next look."""
    _, since_freeze = _busy_sweep(tmp_path, overdue=1.0, late=1.5)
    assert since_freeze >= 0.5, "the wait for an idle moment begins when the sweep is wanted"


def test_settled_process_freezes_what_a_pause_made_and_reference_counts_free_it(
    tmp_path: Path,
) -> None:
    """In a process settled as the daemon's: a block of objects, then a stored transcript."""
    assert _run(_FROZEN, tmp_path) == "frozen"


def test_collector_is_back_after_every_pause_unless_the_caller_had_it_off() -> None:
    """Nested pauses, a pause ended by an exception, a pause begun with the collector off."""
    frozen = gc.get_freeze_count()
    with server._collector_paused():
        with server._collector_paused():
            assert not gc.isenabled()
        assert not gc.isenabled(), "the pause around the one that ended still holds"
    assert gc.isenabled()
    with pytest.raises(RuntimeError, match="the read failed"), server._collector_paused():
        raise RuntimeError("the read failed")
    assert gc.isenabled(), "the collector is back on after a read that failed"
    gc.disable()
    try:
        with server._collector_paused():
            assert not gc.isenabled()
        assert not gc.isenabled(), "a collector that was off is left off"
    finally:
        gc.enable()
    assert gc.get_freeze_count() == frozen, "a process without a keeper freezes nothing"


def test_daemon_that_serves_lets_a_waiting_thread_run_within_half_a_millisecond(
    tmp_path: Path,
) -> None:
    """``start()`` and ``start_async()`` shorten Python's 5 ms; a shorter interval stays."""
    save_config({"remote_password": ""})
    found = sys.getswitchinterval()
    blocking = _make_server(tmp_path, "blocking", find_free_port())
    try:
        sys.setswitchinterval(0.005)
        errors: list[BaseException] = []
        thread = threading.Thread(target=_run_start, args=(blocking, errors), daemon=True)
        thread.start()
        try:
            _wait_until_up(blocking, thread, errors)
            assert sys.getswitchinterval() <= web_server._SWITCH_INTERVAL
        finally:
            _stop_thread(blocking, thread)
        assert errors == []
        awaited = _make_server(tmp_path, "awaited", 0)
        assert asyncio.run(_interval_when_serving(awaited, 0.005)) <= web_server._SWITCH_INTERVAL
        shorter = _make_server(tmp_path, "shorter", 0)
        assert asyncio.run(_interval_when_serving(shorter, 0.0001)) < web_server._SWITCH_INTERVAL
    finally:
        sys.setswitchinterval(found)


def test_collector_is_on_after_a_daemon_replayed_a_stored_chat_to_a_viewer(tmp_path: Path) -> None:
    """A viewer on a real socket resumes the chat; the daemon's process, this one, has no keeper."""
    saved = redirect_persistence(tmp_path)
    try:
        task_id, chat_id = th._add_task("a finished chat of 300 steps")
        for step in range(300):
            th._queue_chat_event({"type": "tool_result", "content": f"output {step}"}, task_id)
        th._flush_chat_events(task_id)
        th._save_task_result("<p>done</p>", task_id=task_id, success=True)
        frozen = gc.get_freeze_count()
        events = asyncio.run(_replayed(_make_server(tmp_path, "replaying", 0), chat_id, task_id))
        assert len(events) >= 300
        assert gc.isenabled(), "the collector is back on after the read"
        assert gc.get_freeze_count() == frozen, "a process without a keeper freezes nothing"
    finally:
        th._close_thread_db()
        restore_persistence(saved)
