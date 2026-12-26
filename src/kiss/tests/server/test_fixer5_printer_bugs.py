# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Fixer-5 JsonPrinter lifecycle bugs (findings F5-05, F5-06).

F5-05 — ``cleanup_task`` removed a task's ``_BashState`` without
invalidating its generation, so a timer flush that had already copied
buffered text (but not yet broadcast) still emitted stale
``system_output`` AFTER the task was cleaned up.  A second
interleaving let ``print(type="bash_stream")``'s post-broadcast tail
touch the *creating* ``_bash_state`` property and permanently
resurrect the freed state under a dead task id.

F5-06 — completed-task cleanup never pruned ``_subscribers[task_id]``,
so a long-lived tab running many sequential tasks accumulated one
stale subscriber entry per completed task forever.

Every interleaving below is arranged with locks the test holds and
events the printer signals, never with sleeps.
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from functools import partial
from typing import Any

from kiss.server.json_printer import JsonPrinter, _BashState

from ._memory_printer import MemoryPrinter

_JOIN_SECONDS = 10.0


class _TimerProbePrinter(MemoryPrinter):
    """Printer that signals when its bash flush timer enters ``flush_bash_output``."""

    def __init__(self) -> None:
        super().__init__()
        self.timer_entered = threading.Event()

    def flush_bash_output(self, task_id: Any) -> None:
        """Signal entry from a thread other than the main one, then flush."""
        if threading.current_thread() is not threading.main_thread():
            self.timer_entered.set()
        super().flush_bash_output(task_id)


class _GatedPrinter(JsonPrinter):
    """Printer whose ``system_output`` transport blocks on a gate.

    Models a slow transport (e.g. ``WebPrinter``'s socket sends) so a
    ``cleanup_task`` can run while a broadcast is still in flight.
    ``entered`` is set once that broadcast has started; ``expired`` is
    set when the gate was never opened within the bound.
    """

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.expired = threading.Event()

    def broadcast(self, event: dict[str, Any]) -> None:
        super().broadcast(event)
        if event.get("type") == "system_output":
            self.entered.set()
            if not self.gate.wait(timeout=_JOIN_SECONDS):
                self.expired.set()


def _buffer_late_fragment(p: JsonPrinter, task_id: str) -> tuple[_BashState, threading.Timer]:
    """Bind *task_id*, stream two fragments, and return its state and armed flush timer.

    The first fragment flushes at once and creates the state; its
    ``last_flush`` is then pushed into the future so the second
    fragment is buffered behind the 0.1 s timer however long the
    thread is descheduled between the prints.  The state's
    ``flush_lock`` is taken before the second print and is still held
    on return: the timer's flush parks on it with the text buffered,
    however late the caller runs.  The caller releases it.
    """
    p._thread_local.task_id = task_id
    p.print("early output", type="bash_stream")
    with p._bash_lock:
        bs = p._bash_states[task_id]
        bs.last_flush = time.monotonic() + 3600
    bs.flush_lock.acquire()
    p.print("late output", type="bash_stream")
    with p._bash_lock:
        timer = bs.timer
    if timer is None:
        bs.flush_lock.release()
        raise AssertionError("the buffered fragment must arm a flush timer")
    return bs, timer


def _wait_state_popped(p: JsonPrinter, task_id: str) -> bool:
    """Wait until ``cleanup_task`` has removed *task_id*'s bash state."""
    deadline = time.monotonic() + _JOIN_SECONDS
    while time.monotonic() < deadline:
        with p._bash_lock:
            if task_id not in p._bash_states:
                return True
        time.sleep(0.005)
    return False


def _late_outputs(p: MemoryPrinter) -> list[dict[str, Any]]:
    return [
        e for e in p.emitted
        if e.get("type") == "system_output" and "late output" in e.get("text", "")
    ]


class TestStaleFlushAfterCleanup(unittest.TestCase):
    """F5-05a: a copied-but-unbroadcast flush dies with the task."""

    def test_timer_flush_after_cleanup_is_dropped(self) -> None:
        p = _TimerProbePrinter()
        # Keep the subscriber alive across cleanup (long linger) so a
        # stale post-cleanup broadcast WOULD be visible in ``emitted``.
        p.subscribe_tab("task-55", "tab-X")
        # The timer's flush captures and broadcasts under flush_lock:
        # with the lock held since before the print it parks with the
        # text still buffered.
        bs, timer = _buffer_late_fragment(p, "task-55")
        # cleanup_task waits on flush_lock too, so it runs on its own
        # thread; it clears the buffer and pops the state BEFORE that wait.
        cleaner = threading.Thread(
            target=p.cleanup_task,
            args=("task-55",),
            kwargs={"subscriber_linger_seconds": 30},
            daemon=True,
        )
        try:
            self.assertTrue(
                p.timer_entered.wait(_JOIN_SECONDS), "the flush timer never fired",
            )
            self.assertEqual(
                bs.buffer, ["late output"],
                "parked timer must not have touched the buffer",
            )
            cleaner.start()
            self.assertTrue(_wait_state_popped(p, "task-55"))
            self.assertEqual(bs.buffer, [], "cleanup_task must clear the buffer")
            self.assertTrue(
                cleaner.is_alive(), "cleanup_task must wait out the held flush_lock",
            )
        finally:
            bs.flush_lock.release()
            timer.join(_JOIN_SECONDS)
            if cleaner.ident is not None:
                cleaner.join(_JOIN_SECONDS)
        self.assertFalse(timer.is_alive())
        self.assertFalse(cleaner.is_alive())
        self.assertEqual(
            _late_outputs(p), [], "stale bash output was broadcast after cleanup_task",
        )

    def test_flush_before_cleanup_still_emits(self) -> None:
        """Regression guard: normal timer flushes are unaffected."""
        p = MemoryPrinter()
        p.subscribe_tab("task-56", "tab-Y")
        bs, timer = _buffer_late_fragment(p, "task-56")
        bs.flush_lock.release()
        timer.join(_JOIN_SECONDS)
        self.assertFalse(timer.is_alive())
        self.assertTrue(
            _late_outputs(p), f"buffered bash output never flushed: {p.emitted!r}",
        )


class TestNoBashStateResurrection(unittest.TestCase):
    """F5-05b: cleanup during a slow broadcast waits for it and stays permanent."""

    def test_cleanup_waits_for_inflight_broadcast_without_resurrection(self) -> None:
        """R5-01: cleanup_task returns only after an authorized in-flight
        bash broadcast (holding ``flush_lock``) has finished, and the
        print's post-broadcast tail does not re-create the freed state."""
        p = _GatedPrinter()

        def _bash_print() -> None:
            p._thread_local.task_id = "task-77"
            p.print("streamed text", type="bash_stream")

        worker = threading.Thread(target=_bash_print, daemon=True)
        cleaner = threading.Thread(
            target=p.cleanup_task,
            args=("task-77",),
            kwargs={"subscriber_linger_seconds": 0},
            daemon=True,
        )
        worker.start()
        try:
            self.assertTrue(
                p.entered.wait(_JOIN_SECONDS), "bash broadcast never started",
            )
            cleaner.start()
            self.assertTrue(_wait_state_popped(p, "task-77"))
            self.assertTrue(
                cleaner.is_alive(),
                "cleanup_task must wait for the in-flight broadcast",
            )
        finally:
            p.gate.set()
            worker.join(_JOIN_SECONDS)
            if cleaner.ident is not None:
                cleaner.join(_JOIN_SECONDS)
        self.assertFalse(p.expired.is_set(), "the gate expired before the release")
        self.assertFalse(worker.is_alive())
        self.assertFalse(cleaner.is_alive())
        with p._bash_lock:
            self.assertNotIn(
                "task-77", p._bash_states,
                "print()'s post-broadcast tail resurrected the freed "
                "bash state under a dead task id",
            )

    def test_tool_result_after_cleanup_does_not_recreate_state(self) -> None:
        p = MemoryPrinter()
        p._thread_local.task_id = "task-78"
        p.print("some output", type="bash_stream")
        p.cleanup_task("task-78", subscriber_linger_seconds=0)
        p.print("result", type="tool_result", tool_name="Bash")
        p.print("Bash", type="tool_call", tool_input={"command": "ls"})
        with p._bash_lock:
            self.assertNotIn("task-78", p._bash_states)


def _note_timer_init(timers: list[object], frame: Any, event: str, _arg: object) -> None:
    """Profile hook: append every ``threading.Timer`` this thread constructs to *timers*."""
    if event == "call" and frame.f_code is threading.Timer.__init__.__code__:
        timers.append(frame.f_locals.get("self"))


def _expire_lingers(p: JsonPrinter) -> None:
    """Move every recorded subscriber-linger deadline into the past."""
    with p._lock:
        for key in p._subscriber_expiry:
            p._subscriber_expiry[key] = time.monotonic() - 1


class TestSubscriberPruning(unittest.TestCase):
    """F5-06: subscriber sets are pruned after the post-task linger."""

    def test_subscribers_survive_linger_then_prune(self) -> None:
        p = MemoryPrinter()
        p.subscribe_tab("task-91", "tab-A")
        p.cleanup_task("task-91", subscriber_linger_seconds=300)
        # Within the linger window post-task broadcasts still fan out.
        self.assertEqual(p._fanout_targets("task-91"), ["tab-A"])
        _expire_lingers(p)
        self.assertEqual(
            p._fanout_targets("task-91"), [],
            "subscriber entry was never pruned after the linger window",
        )

    def test_many_sequential_tasks_do_not_accumulate(self) -> None:
        p = MemoryPrinter()
        timers: list[object] = []
        # Only this thread's calls are watched (sys.setprofile is
        # per-thread): a Timer any other thread builds is not counted.
        previous = sys.getprofile()
        sys.setprofile(partial(_note_timer_init, timers))
        try:
            for i in range(200):
                p.subscribe_tab(f"task-{i}", "tab-B")
                p.cleanup_task(f"task-{i}", subscriber_linger_seconds=3600)
        finally:
            sys.setprofile(previous)
        self.assertEqual(
            timers, [], "cleanup_task must not spawn one timer per completed task",
        )
        # Pruning is opportunistic: any subscriber-map operation after
        # the linger sweeps every expired entry out.
        _expire_lingers(p)
        p._fanout_targets("task-0")
        with p._lock:
            self.assertEqual(
                dict(p._subscribers), {}, "completed-task subscriber entries leaked",
            )
            self.assertEqual(dict(p._subscriber_expiry), {})

    def test_synchronous_prune_with_zero_linger(self) -> None:
        p = MemoryPrinter()
        p.subscribe_tab("task-92", "tab-C")
        p.cleanup_task("task-92", subscriber_linger_seconds=0)
        self.assertEqual(p._fanout_targets("task-92"), [])


if __name__ == "__main__":
    unittest.main()
