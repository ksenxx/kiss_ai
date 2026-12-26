# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""V5-3 / V5-4: the ``result`` event of a real :class:`JsonPrinter`.

* V5-3: a ``bash_stream`` fragment printed within 0.1 s of the previous
  one arms a flush timer.  ``print(type="result")`` used to broadcast
  the result without flushing it, so the timer delivered (and the
  recording persisted) a ``system_output`` below the final answer.
* V5-4: ``result`` and ``usage_info`` used to read the three usage
  offsets in three separate ``_lock`` holds; a ``set_usage_offsets``
  from a side-channel thread between two reads produced one event whose
  cost came from one generation of offsets and whose token / step totals
  from the next.  Pinned with a settrace :class:`Pause` on the second
  read; after the fix the three are read under one hold and the pause
  never triggers.
* The runner's own failure ``result`` (``AgentServer._broadcast_failure_result``:
  a stop, an agent error) bypassed ``print(type="result")`` and so
  that flush; it now flushes the failed task's buffer by task id.
"""

from __future__ import annotations

import contextlib
import functools
import threading
import unittest
from collections.abc import Callable, Iterator
from typing import Any

from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.server.parallel_agent_harness import TaskCapturePrinter
from kiss.tests.server.pause import Pause

_TASK = "v5-result-task"


def _on_timer(_frame_locals: dict[str, Any]) -> bool:
    """Match a flush run by the printer's timer: a *matching* of :class:`Pause`."""
    return isinstance(threading.current_thread(), threading.Timer)


@contextlib.contextmanager
def _pending_output(printer: JsonPrinter, task_id: str) -> Iterator[str]:
    """Stream Bash output of *task_id* until a tail of it is buffered; yield all text streamed.

    The timer's flush is held at its entry until the block ends, so the
    tail is still pending when the block emits the terminal ``result``;
    the timer is then released and joined.
    """
    printer._thread_local.task_id = task_id
    printer.print("Bash", type="tool_call", tool_input={"command": "echo"})
    streamed = ""
    with Pause(JsonPrinter.flush_bash_output.__code__, _on_timer):
        # A fragment 100 ms after the last flush is flushed at once: stream
        # until one is buffered, whatever the load.
        for n in range(50):
            printer.print(f"{n} ", type="bash_stream")
            streamed += f"{n} "
            with printer._bash_lock:
                state = printer._bash_states[task_id]
                if state.buffer:
                    timer = state.timer
                    break
        else:
            raise AssertionError("no fragment stayed buffered")
        yield streamed
    if timer is not None:
        timer.join(10)
        assert not timer.is_alive(), "the flush timer did not finish"


def _assert_flushed_before_result(events: list[dict[str, Any]], streamed: str) -> None:
    """Assert *events* end with ``result``, every text streamed by the task before it."""
    types = [e["type"] for e in events]
    assert "result" in types, types
    assert types[types.index("result") + 1 :] == [], f"after result: {types}"
    output = [e for e in events if e["type"] == "system_output"]
    assert "".join(e["text"] for e in output) == streamed, output
    assert all(e.get("taskId") == _TASK for e in output), output


def _check_terminal_flush(printer: TaskCapturePrinter, finish: Callable[[], None]) -> None:
    """Stream with a tail pending, run *finish* to emit the result, check the order."""
    printer._thread_local.task_id = _TASK
    printer.start_recording()
    with _pending_output(printer, _TASK) as streamed:
        finish()
        _assert_flushed_before_result(printer.captured, streamed)
    _assert_flushed_before_result(printer.captured, streamed)  # the released timer sent none
    printer._thread_local.task_id = _TASK
    _assert_flushed_before_result(printer.stop_recording(), streamed)


class TestResultFlushesPendingBashOutput(unittest.TestCase):
    """V5-3: nothing streamed by the task lands after its ``result``."""

    def test_no_system_output_after_result(self) -> None:
        printer = TaskCapturePrinter()
        _check_terminal_flush(printer, functools.partial(printer.print, "done", type="result"))


def _fail(server: AgentServer) -> None:
    """Emit the runner's own failure result of the task, from a thread bound to no task."""
    server.printer._thread_local.task_id = ""
    server._broadcast_failure_result(
        agent=None, result_summary="Task stopped by user",
        task_history_id=_TASK, tab_id="v5-tab",
    )


class TestRunnerFailureResultFlushesPendingBashOutput(unittest.TestCase):
    """The runner's own terminal ``result`` (a stop, an error) flushes the task's output too.

    ``_broadcast_failure_result`` runs on the worker thread AFTER
    ``ChatSorcarAgent.run`` restored the thread's previous task
    binding, so the flush has to be keyed by the failed task's id, not
    by the thread.
    """

    def test_no_system_output_after_the_runner_result(self) -> None:
        printer = TaskCapturePrinter()
        server = AgentServer(printer)  # built before the output streams: no gap opens
        _check_terminal_flush(printer, functools.partial(_fail, server))

    def test_a_task_without_streamed_output_just_gets_the_result(self) -> None:
        printer = TaskCapturePrinter()
        AgentServer(printer)._broadcast_failure_result(
            agent=None, result_summary="Task failed: boom",
            task_history_id="v5-no-bash", tab_id="v5-tab",
        )
        AgentServer(printer)._broadcast_failure_result(
            agent=None, result_summary="Task failed: setup", task_history_id=None, tab_id="v5-tab",
        )
        self.assertEqual(
            [(e["type"], e.get("taskId"), e.get("tabId")) for e in printer.captured],
            [("result", "v5-no-bash", None), ("result", None, "v5-tab")],
        )


class TestResultReadsOffsetsAtomically(unittest.TestCase):
    """V5-4: cost, tokens and steps of one event come from one generation."""

    def test_offsets_written_mid_event_do_not_mix(self) -> None:
        printer = TaskCapturePrinter()
        printer.set_usage_offsets(_TASK, 1.0, 1, 1)
        # One rendezvous: the emitter held at a second, separate offset read
        # (unfixed) or the emitter done (fixed: one locked read, no hold).
        rendezvous = threading.Event()

        def emit_result() -> None:
            printer._thread_local.task_id = _TASK
            try:
                printer.print(
                    "done", type="result",
                    total_tokens=0, cost="$0.0000", step_count=0, cost_usd=0.0,
                )
            finally:
                rendezvous.set()

        def second_read(frame_locals: dict[str, Any]) -> bool:
            held = frame_locals.get("offsets") is printer._tokens_offsets
            if held:
                rendezvous.set()
            return held

        emitter = threading.Thread(target=emit_result, name="v5-emitter", daemon=True)
        try:
            with Pause(JsonPrinter._read_offset.__code__, second_read) as hold:
                emitter.start()
                self.assertTrue(rendezvous.wait(10), "the emitter neither paused nor finished")
                printer.set_usage_offsets(_TASK, 2.0, 2, 2)
                self.assertFalse(hold.expired)
        finally:
            emitter.join(10)
        self.assertFalse(emitter.is_alive())
        results = [e for e in printer.captured if e["type"] == "result"]
        self.assertEqual(len(results), 1)
        seen = (results[0]["cost_usd"], results[0]["total_tokens"], results[0]["step_count"])
        self.assertIn(seen, [(1.0, 1, 1), (2.0, 2, 2)])
        self.assertEqual(results[0]["cost"], f"${seen[0]:.4f}")


if __name__ == "__main__":
    unittest.main()
