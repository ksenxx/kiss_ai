"""An injected Stop inside ``_queue_chat_event`` never wedges event persistence.

The daemon stops a task by injecting ``KeyboardInterrupt`` into its thread
(``PyThreadState_SetAsyncExc``); the task thread may be inside
``persistence._queue_chat_event`` at that moment.  Before the fix the
event queue was a stdlib ``queue.Queue`` whose ``put`` runs Python-level
``Condition.__enter__``/``__exit__`` code: a Stop delivered right after
the queue mutex was taken leaked it for good (every later producer and
the writer blocked forever, ``_flush_chat_events`` spun), a Stop between
``deque.append`` and ``unfinished_tasks += 1`` killed the writer thread
with ``ValueError('task_done() called too many times')``, and a Stop
between the per-task reservation and the ``try`` stranded the
reservation so every later ``_flush_chat_events(task_id)`` hung.

This test reproduces the daemon's mechanism (real injections at random
moments into a producer thread, no monkeypatching) and asserts the three
invariants: the writer thread never dies, ``_pending_cond`` is always
acquirable, and every event whose ``_queue_chat_event`` returned is
persisted by a flush that returns promptly.

An injected exception that lands inside a ``__del__`` is reported as
"unraisable" and dropped by CPython; the flat-out producer triggers the
cyclic collector, which runs the finalizers of objects earlier tests of
the same process left behind.  The collector is therefore off during the
injection loop, and a Stop that still goes missing is re-injected once,
as the daemon's watchdog (``_force_stop_thread``) does, before the test
calls the producer wedged.

The producer's flat-out loop lives in a frame of its own (``spin``):
CPython 3.13 leaves a ``while`` loop's back-edge outside the exception
table of the handlers of its own frame (cpython gh-130279), so a Stop
raised on the back-edge of a loop written inside the ``try`` would
escape the ``except KeyboardInterrupt`` and kill the producer; raised
in ``spin``, it reaches the producer at its covered call.

For each Stop the injecting thread takes the interpreter from the
flat-out producer several times, and gets it one switch interval after
it asks.  At the usual 5 ms the producer queued some 140,000 events
meanwhile, all of which the writer had to persist before the next Stop:
where a disk takes 80,000 a second (the Windows machine of the test
runs, alone) the 250 Stops needed 460 s, against the 240 s the child is
given.  The child therefore hands the interpreter over every 0.5 ms
(``_SWITCH_S``): a Stop finds about a thousand events queued, and lands,
as before, at whichever check point the producer has reached.

The injections run in a child interpreter with its own KISS home: a
writer they wedge cannot be drained, and every drain of the process (the
tests' database reset, the exit hook) would wait for it for good.  A
failing child reports and leaves without draining; a hung one is ended
with its stacks.
"""

from __future__ import annotations

import faulthandler
import gc
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import kiss.agents.sorcar.persistence as th
from kiss.server.task_runner import inject_keyboard_interrupt
from kiss.tests.persistence_helpers import queued_events

_INJECTIONS = 250
_SWITCH_S = 0.0005


def test_injected_stops_inside_queue_chat_event_never_wedge_the_writer(tmp_path: Path) -> None:
    """Hundreds of real Stops landing inside ``_queue_chat_event`` leave the
    writer alive, the condition free, and every returned event persisted."""
    proc = subprocess.run(
        [sys.executable, "-c", f"import {__name__} as m; m.run_injections()"],
        env={**os.environ, "KISS_HOME": str(tmp_path)},
        capture_output=True, text=True, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-5000:]


def run_injections() -> None:
    """Child-process body of the test above; exits at once, undrained, on a failure."""
    faulthandler.dump_traceback_later(240, exit=True)
    gc.collect()
    gc.disable()
    sys.setswitchinterval(_SWITCH_S)
    try:
        _inject_stops()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


def _inject_stops() -> None:
    """Inject the Stops into a flat-out producer and check the three invariants."""
    task_id, _chat = th._add_task("stop inside _queue_chat_event")
    event = json.dumps({"type": "text", "text": "x"})
    th._queue_chat_event(event, task_id)
    th._flush_chat_events(task_id)
    writer = th._event_writer_thread
    assert writer is not None and writer.is_alive()

    stop = threading.Event()
    in_loop = threading.Event()
    paused = threading.Event()
    resume = threading.Event()
    returned = [0]

    def spin() -> None:
        """Queue events flat out until stopped (its own frame, see above)."""
        in_loop.set()
        while not stop.is_set():
            th._queue_chat_event(event, task_id)
            returned[0] += 1

    def producer() -> None:
        """Queue events until stopped; park after every injected Stop."""
        while not stop.is_set():
            try:
                spin()
            except KeyboardInterrupt:
                in_loop.clear()
                paused.set()
                resume.wait()
                resume.clear()

    prod = threading.Thread(target=producer, name="s6-producer", daemon=True)
    prod.start()
    assert prod.ident is not None
    problems: list[str] = []
    for n in range(_INJECTIONS):
        assert in_loop.wait(5), f"injection {n}: the producer never re-entered its loop"
        time.sleep(random.uniform(0.0, 0.0004))
        assert inject_keyboard_interrupt(prod.ident) == 1
        if not paused.wait(5) and not paused.is_set():
            # Lost (landed in a finalizer): the watchdog's retry.
            assert inject_keyboard_interrupt(prod.ident) == 1
        if not paused.wait(5):
            problems.append(
                f"injection {n}: the producer did not receive the Stop within 5 s "
                "(blocked in a leaked lock)"
            )
            break
        if th._pending_cond.acquire(timeout=0.5):
            th._pending_cond.release()
        else:
            problems.append(f"injection {n}: _pending_cond stayed held after the Stop")
            break
        if th._event_writer_thread is not writer or not writer.is_alive():
            problems.append(f"injection {n}: the writer thread died or was replaced")
            break
        # Let the writer catch up while the producer is parked (the flat-out
        # producer starves it of the GIL), so the final flush stays short.
        drained = time.monotonic() + 30
        while th._pending_count() > 5000 and time.monotonic() < drained:
            time.sleep(0.005)
        if (pending := th._pending_count()) > 5000:
            problems.append(f"injection {n}: the writer never drained {pending} events")
            break
        paused.clear()
        resume.set()
    stop.set()
    resume.set()
    prod.join(5)
    assert not prod.is_alive(), "the producer did not stop"
    assert not problems, problems

    flushed = threading.Event()

    def flush() -> None:
        """Wait for the task's events; must return promptly."""
        th._flush_chat_events(task_id)
        flushed.set()

    flusher = threading.Thread(target=flush, name="s6-flusher", daemon=True)
    flusher.start()
    assert flushed.wait(10), "_flush_chat_events(task_id) did not return within 10 s"
    assert queued_events(task_id) == 0
    assert th._pending_count() == 0
    row = th._get_db().execute(
        "SELECT COUNT(*) AS n FROM events WHERE task_id = ?", (task_id,),
    ).fetchone()
    persisted = int(row["n"]) - 1  # minus the warm-up event
    # An event whose call returned is persisted; a Stop landing after the
    # publication but before the call returned may add one more per injection.
    assert returned[0] <= persisted <= returned[0] + _INJECTIONS, (returned[0], persisted)
    assert th._event_writer_thread is writer and writer.is_alive()
