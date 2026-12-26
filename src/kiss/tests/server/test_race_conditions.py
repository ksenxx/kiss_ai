# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test for the autocomplete worker's double-spawn race.

The first caller of ``_AutocompleteMixin._ensure_complete_worker`` is
held (:class:`~kiss.tests.server.pause.Pause`) inside the queue
construction of its check-then-init, so every other caller lands in
that window for sure; the real worker loop runs and is stopped by the
real ``_stop_complete_worker``.
"""

from __future__ import annotations

import queue
import threading
import time
from functools import partial
from typing import Any, cast

from kiss.server.autocomplete import _AutocompleteMixin
from kiss.tests.server.pause import Pause, Pauses, on_thread


def _note_build(
    starters: list[threading.Thread],
    built: list[tuple[threading.Thread, queue.Queue[Any]]],
    frame_locals: dict[str, Any],
) -> bool:
    """Note a starter's queue construction and let it go on: a *matching* of :class:`Pause`."""
    if threading.current_thread() in starters:
        built.append((threading.current_thread(), frame_locals["self"]))
    return False


def _note_asking(
    lock: object,
    starters: list[threading.Thread],
    asking: list[threading.Thread],
    frame_locals: dict[str, Any],
) -> bool:
    """Note a starter asking for *lock* and let it go on: a *matching* of :class:`Pause`."""
    if threading.current_thread() in starters and frame_locals.get("self") is lock:
        asking.append(threading.current_thread())
    return False


def _note_worker(
    instance: object, workers: list[threading.Thread], frame_locals: dict[str, Any]
) -> bool:
    """Note a worker loop of *instance* and let it go on: a *matching* of :class:`Pause`."""
    if frame_locals.get("self") is instance:
        workers.append(threading.current_thread())
    return False


def _start_worker(
    instance: _AutocompleteMixin, errors: list[BaseException], done: list[threading.Thread]
) -> None:
    """Run ``_ensure_complete_worker``, recording how the call ended."""
    try:
        instance._ensure_complete_worker()
    except BaseException as e:  # noqa: BLE001 - reported by the test
        errors.append(e)
    done.append(threading.current_thread())


class TestAutocompleteWorkerDoubleSpawn:
    """``_ensure_complete_worker`` called from many threads starts one worker.

    Two callers that both observed ``self._complete_worker is None``
    would each create a queue and a worker thread; the second overwrites
    the first's references on ``self``, leaving one worker reading an
    orphaned queue forever and producers enqueuing into a queue that a
    different worker drains.
    """

    def test_double_spawn(self) -> None:
        instance = _AutocompleteMixin()
        # The pure-Python RLock: a real reentrant lock whose acquire a Pause can see.
        lock = threading._RLock()
        instance._state_lock = cast(threading.RLock, lock)
        instance._complete_queue = None
        instance._complete_worker = None
        instance._complete_stopped = False
        errors: list[BaseException] = []
        done: list[threading.Thread] = []
        starters = [
            threading.Thread(target=_start_worker, args=(instance, errors, done), daemon=True)
            for _ in range(16)
        ]
        built: list[tuple[threading.Thread, queue.Queue[Any]]] = []
        asking: list[threading.Thread] = []
        workers: list[threading.Thread] = []
        init = queue.Queue.__init__.__code__
        hold = Pause(init, partial(on_thread, starters[0]))
        with Pauses(
            Pause(init, partial(_note_build, starters, built)),
            hold,
            Pause(type(lock).acquire.__code__, partial(_note_asking, lock, starters, asking)),
            Pause(_AutocompleteMixin._complete_worker_loop.__code__,
                  partial(_note_worker, instance, workers)),
        ):
            try:
                starters[0].start()
                assert hold.paused.wait(10), "the first caller never built the queue"
                for t in starters[1:]:
                    t.start()
                # Every other caller reaches the lock (or, without it, builds a
                # queue or returns) while the first is held inside the check-then-init.
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and not set(starters[1:]) <= (
                    set(asking) | {t for t, _ in built} | set(done)
                ):
                    time.sleep(0.01)
                assert set(starters[1:]) <= set(asking) | {t for t, _ in built} | set(done)
                assert done == [], "a caller passed the held init"
            finally:
                hold.release()
                deadline = time.monotonic() + 20
                for t in starters:
                    if t.ident is not None:
                        t.join(max(0.0, deadline - time.monotonic()))
                while len(workers) < len(built) and time.monotonic() < deadline:
                    time.sleep(0.01)  # each built queue's worker enters its loop on its own
                worker = instance._complete_worker
                instance._stop_complete_worker()
                # A worker reads whichever queue is on the instance when it runs, so
                # one queue may have every duplicate as consumer: a sentinel for each.
                for _, q in built:
                    for _ in built:
                        q.put(None)
                for w in workers:
                    w.join(max(0.0, deadline - time.monotonic()))
                assert not [w for w in workers if w.is_alive()], "a worker was left running"
        assert not hold.expired
        assert sorted(map(id, done)) == sorted(map(id, starters)), "a caller hung"
        assert errors == []
        assert [t for t, _ in built] == [starters[0]]
        assert instance._complete_queue is not None
        assert worker is not None and workers == [worker]
        assert not worker.is_alive()
