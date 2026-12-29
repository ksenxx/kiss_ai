# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The event writer's queue, flush and stop under races and in broken states.

``_queue_chat_event`` / ``_flush_chat_events`` historically read the
module-global ``_event_writer_thread`` twice::

    if _event_writer_thread is None or not _event_writer_thread.is_alive():

A concurrent ``_stop_event_writer()`` nulling the global between the
``None``-check and the ``.is_alive()`` attribute access raised
``AttributeError: 'NoneType' object has no attribute 'is_alive'`` on the
hot event path.  ``_flush_chat_events`` also returned early (events still
queued) when the writer thread had not started yet, and waited forever
for a ``task_done()`` when the writer reference was a thread that had
died with an event still queued.

The writer copies the head of the queue while producers append to its
tail without the lock.  It once did so through an iterator over the live
deque, made in one call and read in the next: a producer that got the
interpreter between the two made the read raise ``RuntimeError: deque
mutated during iteration``, and the writer thread ended with it.

Each scenario runs in its own child ``python`` bounded by a timeout: the
regressions it looks for hang a flush, and a hung flush (or a poisoned
queue that the test's own drain would wait on) must fail the test, not
stall the suite or leave live writers behind a restored database.
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import cast

import kiss.agents.sorcar.persistence as th
from kiss.core.locked import locked_call
from kiss.core.processes import run_process_group
from kiss.tests.conftest import source_pinned_env

_EVENTS_PER_THREAD = 40
_PRODUCER_THREADS = 5


def _run_scenario(tmp_path: Path, scenario: str) -> None:
    """Run the module function *scenario* on *tmp_path* in a child ``python``, 120 s at most.

    The child runs with its ``assert`` statements on, whatever
    ``PYTHONOPTIMIZE`` the session inherited: they are the scenario's checks.
    """
    code = f"import sys\nfrom {__name__} import {scenario}\n{scenario}(sys.argv[1])\n"
    run = run_process_group(
        [sys.executable, "-c", code, str(tmp_path)], 120,
        env=source_pinned_env(PYTHONOPTIMIZE="0"))
    assert run.returncode == 0, run.stdout + run.stderr


def _task_in(root: str, title: str) -> str:
    """Point persistence at a fresh database under *root* and add a task titled *title*."""
    kiss_dir = Path(root) / ".kiss"
    kiss_dir.mkdir(parents=True, exist_ok=True)
    th._KISS_DIR = kiss_dir
    th._DB_PATH = kiss_dir / "history.db"
    return th._add_task(title)[0]


def _persisted(task_id: str) -> list[dict[str, object]]:
    """Return the persisted events of *task_id*."""
    chat = th._load_chat_events_by_task_id(task_id)
    assert chat is not None
    return cast(list[dict[str, object]], chat["events"])


def _produce(worker: int, task_id: str, errors: list[BaseException]) -> None:
    """Queue this *worker*'s labelled events, flushing every tenth and at the end."""
    try:
        for i in range(_EVENTS_PER_THREAD):
            time.sleep(random.uniform(0, 0.005))
            th._queue_chat_event({"type": "text_delta", "text": f"w{worker}-e{i}"}, task_id)
            if i % 10 == 0:
                th._flush_chat_events()
        th._flush_chat_events()
    except BaseException as exc:  # noqa: BLE001 - collected for assert
        errors.append(exc)


def _disrupt(stop: threading.Event, errors: list[BaseException]) -> None:
    """Stop the writer at random intervals until *stop* is set."""
    try:
        while not stop.is_set():
            time.sleep(random.uniform(0, 0.01))
            th._stop_event_writer()
    except BaseException as exc:  # noqa: BLE001 - collected for assert
        errors.append(exc)


def stress_scenario(root: str) -> None:
    """Five producers queue and flush while a disruptor stops the writer: nothing raises,
    every labelled event is persisted exactly once."""
    task_id = _task_in(root, "event writer race stress task")
    errors: list[BaseException] = []
    stop = threading.Event()
    threads = [
        threading.Thread(target=_produce, args=(w, task_id, errors), daemon=True)
        for w in range(_PRODUCER_THREADS)
    ]
    disruptor = threading.Thread(target=_disrupt, args=(stop, errors), daemon=True)
    try:
        for thread in [*threads, disruptor]:
            thread.start()
        deadline = time.monotonic() + 60
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
    finally:
        stop.set()
    disruptor.join(10)
    alive = [t.name for t in [*threads, disruptor] if t.is_alive()]
    assert not alive, f"threads still running: {alive}"
    assert not errors, f"threads raised: {errors!r}"
    th._flush_chat_events()
    texts = Counter(str(event["text"]) for event in _persisted(task_id))
    expected = Counter(
        f"w{w}-e{i}" for w in range(_PRODUCER_THREADS) for i in range(_EVENTS_PER_THREAD))
    assert texts == expected


def _queue_raw(task_id: str, event: dict[str, object]) -> None:
    """Put *event* on the writer's queue without starting a writer."""
    th._event_deque.append((task_id, json.dumps(event), time.time(), th._current_db_path()))


def writer_not_started_scenario(root: str) -> None:
    """Events queued before the writer ever started are persisted by the flush."""
    task_id = _task_in(root, "flush before writer start task")
    th._stop_event_writer()
    _queue_raw(task_id, {"type": "text_delta", "text": "x"})
    assert th._event_writer_thread is None
    th._flush_chat_events()
    assert [event["text"] for event in _persisted(task_id)] == ["x"]


def _do_nothing() -> None:
    """The body of a writer thread that dies at once."""


def dead_writer_scenario(root: str) -> None:
    """A writer reference to a dead thread, an event queued: the flush restarts the writer."""
    task_id = _task_in(root, "flush dead writer task")
    dead = threading.Thread(target=_do_nothing, name="dead-writer")
    dead.start()
    dead.join()
    th._event_writer_stop.clear()
    th._event_writer_thread = dead
    _queue_raw(task_id, {"type": "result", "content": "hello"})
    assert th._pending_count() == 1
    th._flush_chat_events()
    assert [event["content"] for event in _persisted(task_id)] == ["hello"]


#: Batches ``batch_take_scenario`` takes while the producer appends.  The iterator the writer
#: once took a batch through was cut by an append in about one batch of 250 there (measured
#: on macOS, Linux and Windows), within the first 30 ms.
_BATCHES_UNDER_APPENDS = 20_000
_BACKLOG = 20_000


def _append_flat_out(item: tuple[str, str, float, str], stop: threading.Event) -> None:
    """Append *item* to the writer's queue as fast as this thread gets the interpreter.

    As ``_queue_chat_event`` appends: without ``_pending_cond``.  At most
    ``_BACKLOG`` events stand in the queue.
    """
    while not stop.is_set():
        if len(th._event_deque) < _BACKLOG:
            th._event_deque.append(item)


def batch_take_scenario(root: str) -> None:
    """A producer appends while the head of the queue is taken, batch after batch.

    No writer thread runs meanwhile: the scenario takes and pops the
    batches with the writer's own two steps, as the writer's loop calls
    them, and persists nothing, so it gets through thousands of batches
    a second.  The interpreter goes from thread to thread every 10 µs,
    so the producer comes between two steps of a take many times a
    second, as it does once in a long while at the usual 5 ms.  A writer
    then persists what is left.
    """
    task_id = _task_in(root, "event writer batch take task")
    th._stop_event_writer()
    assert th._event_writer_thread is None
    item = (task_id, json.dumps({"type": "text_delta", "text": "x"}), time.time(),
            th._current_db_path())
    stop = threading.Event()
    producer = threading.Thread(target=_append_flat_out, args=(item, stop), daemon=True)
    usual = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    producer.start()
    taken = 0
    try:
        for _ in range(_BATCHES_UNDER_APPENDS):
            batch = locked_call(th._pending_cond, th._take_batch_locked)
            assert all(event is item for event in batch)
            locked_call(th._pending_cond, th._release_batch_locked, len(batch))
            taken += len(batch)
    finally:
        stop.set()
        producer.join(10)
        sys.setswitchinterval(usual)
    assert taken > _BATCHES_UNDER_APPENDS, taken
    left = th._pending_count()
    th._flush_chat_events()
    assert th._pending_count() == 0
    assert len(_persisted(task_id)) == left


def test_five_thread_stress_no_attribute_error_no_lost_events(tmp_path: Path) -> None:
    _run_scenario(tmp_path, "stress_scenario")


def test_flush_blocks_until_persisted_when_writer_not_started(tmp_path: Path) -> None:
    _run_scenario(tmp_path, "writer_not_started_scenario")


def test_flush_does_not_hang_when_writer_thread_dead(tmp_path: Path) -> None:
    _run_scenario(tmp_path, "dead_writer_scenario")


def test_a_producer_that_appends_while_the_writer_takes_its_batch_does_not_end_the_writer(
    tmp_path: Path,
) -> None:
    _run_scenario(tmp_path, "batch_take_scenario")
