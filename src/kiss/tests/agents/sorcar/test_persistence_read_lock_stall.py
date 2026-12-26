"""Transcript loaders must not hold the read lock while decoding JSON.

``_rw_lock`` is writer-preferring: while the event-writer thread (or a
synchronous ``_append_chat_event``) waits for the write lock, every new
reader waits too.  The transcript loaders used to run ``json.loads`` on
every event row — and ``json.dumps`` again for the byte budget — inside
``_rw_lock.read_lock()``, so one load of a large transcript stalled
every write in the process for its whole Python-side decode, not just
for the SQL fetch.

Each test below builds one task whose events are cheap to fetch but
expensive to decode and runs a loader on a helper thread.  A
``sys.setprofile`` hook on that thread parks it inside one call of the
JSON decoder halfway through the transcript (``JSONDecoder.raw_decode``
reads a row for the loaders, and for ``json.loads`` too); while it is
parked, a writer thread tries to take the write lock.  With the decode
outside the read lock the writer gets in at once; with the decode under
it the writer stays out until the loader is released, and the probe's
deadline expires.  Every wait is bounded, the park included, so a stuck
lock fails the test instead of hanging it.

Everything is real: the real database, lock, writer thread and loaders.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

from kiss.agents.sorcar import persistence

EVENTS = 1500
#: The call of the JSON decoder that the loader is parked in: well inside
#: the per-event decode loop.
PARK_AT_CALL = EVENTS // 2
#: How long the writer probe may take to get the lock.
PROBE_TIMEOUT_S = 10.0
#: How long the loader stays parked at most; longer than the probe wait.
PARK_TIMEOUT_S = 3 * PROBE_TIMEOUT_S


def heavy_event(i: int) -> dict[str, object]:
    """An event that is a few KB to transfer but hundreds of objects to decode."""
    return {
        "type": "tool_result",
        "text": f"result {i} " + "x" * 64,
        "data": [{"k": j, "v": "abc", "w": [1, 2, 3]} for j in range(120)],
    }


def add_heavy_task(chat_id: str) -> tuple[str, str]:
    """Insert one task with ``EVENTS`` heavy events and return ``(task_id, chat_id)``."""
    task_id, chat_id = persistence._add_task("heavy task", chat_id)
    for i in range(EVENTS):
        persistence._queue_chat_event(heavy_event(i), task_id)
    persistence._flush_chat_events(task_id)
    return task_id, chat_id


class DecodePark:
    """``sys.setprofile`` hook of the loader thread: parks it in one call of the JSON decoder."""

    def __init__(self) -> None:
        self.calls = 0
        self.parked = threading.Event()
        self.release = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        """Park the thread on the ``PARK_AT_CALL``-th ``JSONDecoder.raw_decode`` call."""
        if event != "call" or frame.f_code is not json.JSONDecoder.raw_decode.__code__:
            return
        self.calls += 1
        if self.calls == PARK_AT_CALL:
            self.parked.set()
            self.release.wait(PARK_TIMEOUT_S)


def run_load(
    load: Callable[[], Any], park: DecodePark, outcome: dict[str, Any],
) -> None:
    """Thread body: run *load* under *park*, recording its result or exception."""
    sys.setprofile(park)
    try:
        outcome["result"] = load()
    except BaseException as exc:  # re-raised by the main thread
        outcome["error"] = exc
    finally:
        sys.setprofile(None)


def take_write_lock(acquired: threading.Event) -> None:
    """Thread body: take and release the write lock once, then signal."""
    with persistence._rw_lock.write_lock():
        acquired.set()


def assert_lock_released_for_decode(load: Callable[[], Any]) -> Any:
    """Run *load*, assert a writer gets the lock mid-decode, and return the load's result."""
    park = DecodePark()
    outcome: dict[str, Any] = {}
    acquired = threading.Event()
    loader = threading.Thread(target=run_load, args=(load, park, outcome), daemon=True)
    writer = threading.Thread(target=take_write_lock, args=(acquired,), daemon=True)
    loader.start()
    try:
        assert park.parked.wait(PROBE_TIMEOUT_S), (
            f"the loader made only {park.calls} calls of the JSON decoder"
        )
        writer.start()
        got_in = acquired.wait(PROBE_TIMEOUT_S)
    finally:
        park.release.set()
        loader.join(PARK_TIMEOUT_S)
        if writer.ident is not None:
            writer.join(PARK_TIMEOUT_S)
    assert not loader.is_alive() and not writer.is_alive(), "a lock never came free"
    if "error" in outcome:
        raise outcome["error"]
    assert got_in, "a writer could not take the lock while the transcript was decoded"
    return outcome["result"]


def test_load_all_chat_events_decodes_outside_the_read_lock(kiss_home: Path) -> None:
    """``_load_all_chat_events_by_chat_id`` (with a byte budget) decodes after the SELECTs."""
    task_id, chat_id = add_heavy_task("")

    tasks, truncated = assert_lock_released_for_decode(
        lambda: persistence._load_all_chat_events_by_chat_id(chat_id, max_json_bytes=10**9),
    )
    assert not truncated
    assert [t["task_id"] for t in tasks] == [task_id]
    assert len(tasks[0]["events"]) == EVENTS
    assert tasks[0]["events"][7]["text"] == heavy_event(7)["text"]


def test_load_by_task_id_decodes_outside_the_read_lock(kiss_home: Path) -> None:
    """``_load_chat_events_by_task_id`` decodes after the SELECTs."""
    task_id, _chat_id = add_heavy_task("")

    session = assert_lock_released_for_decode(
        lambda: persistence._load_chat_events_by_task_id(task_id),
    )
    assert session is not None and session["task_id"] == task_id
    assert len(session["events"]) == EVENTS


def test_adjacent_task_decodes_outside_the_read_lock(kiss_home: Path) -> None:
    """``_get_adjacent_task_by_chat_id`` decodes after the SELECTs."""
    heavy_id, chat_id = add_heavy_task("")
    time.sleep(0.01)
    current_id, _ = persistence._add_task("current", chat_id)

    session = assert_lock_released_for_decode(
        lambda: persistence._get_adjacent_task_by_chat_id(chat_id, current_id, "prev"),
    )
    assert session is not None and session["task_id"] == heavy_id
    assert len(session["events"]) == EVENTS
