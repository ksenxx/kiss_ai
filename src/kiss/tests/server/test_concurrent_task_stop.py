# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests: stopping one task while another runs concurrently.

Reproduces the bug where stopping a task corrupts the concurrent task's
printer state (stream parsing and recording), which on the frontend
manifests as panels collapsing or going blank.

Covers both directions:
- Stopping a non-worktree task while a worktree task runs
- Stopping a worktree task while a non-worktree task runs

Root causes fixed:

1. Stream state (``_current_block_type``) and recording
   (``_recording``) were shared instance attributes.  Now thread-local
   / per-tab.

2. Bash buffering state (``_bash_state``) was a single shared instance.
   Two concurrent tabs shared ``buffer``, ``streamed`` and ``timer``,
   causing cross-contamination.  Now per-tab via ``_bash_states`` dict.

3. ``_flush_bash`` had a TOCTOU: the buffer was captured, the lock was
   released before ``broadcast()``, allowing the task's cleanup +
   ``start_recording()`` to slip in and the stale text to leak into the
   new recording.  Now capture and ``broadcast()`` are one critical
   section under the task's ``flush_lock``, which ``cleanup_task`` also
   takes.
"""

from __future__ import annotations

import threading
import unittest
from collections.abc import Callable
from functools import partial
from typing import Any

from kiss.core.locked import locked_call
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.tests.server.conftest import run_recording, run_workers
from kiss.tests.server.pause import Pause, noted_taking


def _run_pair(first: Callable[[], object], second: Callable[[], object]) -> None:
    """Run two task threads to completion within 10 s and re-raise what either raised."""
    errors = run_workers([first, second], timeout=10)
    assert not errors, errors


def _types(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events]


def _never_called() -> None:
    """Body of a flush timer the test cancels before it can fire."""
    raise AssertionError("cancelled timer fired")


#: ``(first, second)`` task ids of each scenario: a non-worktree and a
#: worktree task, in both orders.
_ROLES = (("nwt", "wt"), ("wt", "nwt"))


class TestRecordingIsolation(unittest.TestCase):
    """Recording must be per-task so one task's stop or start leaves another's events alone."""

    def test_stop_recording_does_not_destroy_concurrent_recording(self) -> None:
        """A task that stops its recording while the other records leaves that one intact."""
        for stopper, survivor in _ROLES:
            with self.subTest(stopper=stopper):
                self._check_stop_keeps_other_recording(stopper, survivor)

    def _check_stop_keeps_other_recording(self, stopper: str, survivor: str) -> None:
        printer = JsonPrinter()
        both_recording = threading.Barrier(2, timeout=5)
        stopped = threading.Barrier(2, timeout=5)
        results: dict[str, list[dict[str, Any]]] = {}

        def survive() -> None:
            printer._thread_local.task_id = survivor
            printer.start_recording()
            printer.broadcast({"type": "thinking_start"})
            both_recording.wait()
            stopped.wait()
            printer.broadcast({"type": "thinking_delta", "text": "hi"})
            results[survivor] = printer.stop_recording()

        def stop() -> None:
            printer._thread_local.task_id = stopper
            printer.start_recording()
            printer.broadcast({"type": "tool_call", "name": "Read"})
            both_recording.wait()
            results[stopper] = printer.stop_recording()
            stopped.wait()

        _run_pair(survive, stop)
        assert _types(results[stopper]) == ["tool_call"]
        assert _types(results[survivor]) == ["thinking_start", "thinking_delta"]

    def test_start_recording_does_not_overwrite_concurrent_recording(self) -> None:
        """A task that starts recording while the other records leaves that one intact.

        The second task's start lands strictly between the first task's
        two events: the first waits for it before sending its second.
        """
        for first, second in _ROLES:
            with self.subTest(first=first):
                self._check_start_keeps_other_recording(first, second)

    def _check_start_keeps_other_recording(self, first: str, second: str) -> None:
        printer = JsonPrinter()
        first_recording = threading.Barrier(2, timeout=5)
        second_recorded = threading.Barrier(2, timeout=5)
        results: dict[str, list[dict[str, Any]]] = {}

        def record_first() -> None:
            printer._thread_local.task_id = first
            printer.start_recording()
            printer.broadcast({"type": "tool_call", "name": "Bash"})
            first_recording.wait()
            second_recorded.wait()
            printer.broadcast({"type": "tool_result", "content": "ok"})
            results[first] = printer.stop_recording()

        def record_second() -> None:
            printer._thread_local.task_id = second
            first_recording.wait()
            printer.start_recording()
            printer.broadcast({"type": "text_delta", "text": "hi"})
            second_recorded.wait()
            results[second] = printer.stop_recording()

        _run_pair(record_first, record_second)
        assert _types(results[first]) == ["tool_call", "tool_result"]
        assert _types(results[second]) == ["text_delta"]

    def test_peek_recording_returns_per_tab_events(self) -> None:
        """peek_recording returns only the calling tab's events."""
        printer = JsonPrinter()
        printer._thread_local.task_id = "A"
        printer.start_recording()
        printer.broadcast({"type": "tool_call", "name": "Read"})
        events = printer.peek_recording_for_task(printer.thread_binding())
        assert len(events) == 1
        assert events[0]["type"] == "tool_call"
        printer.broadcast({"type": "tool_result", "content": "ok"})
        events = printer.stop_recording()
        assert len(events) == 2


class TestConcurrentStopScenario(unittest.TestCase):
    """Stopping one task while the other streams thinking keeps the streamer's block type."""

    def test_stop_preserves_concurrent_stream_routing(self) -> None:
        """The streamer's tokens stay ``thinking_delta`` across the other task's stop.

        Interleaving: the streamer opens a thinking block; the stopper
        leaves its own (``thinking_callback(False)``), streams a text
        token and stops recording; only then does the streamer send its
        next token and close its block.  Both directions are run.
        """
        for stopper, streamer in _ROLES:
            with self.subTest(stopper=stopper):
                self._check_stop_keeps_stream_routing(stopper, streamer)

    def _check_stop_keeps_stream_routing(self, stopper: str, streamer: str) -> None:
        printer = JsonPrinter()
        thinking = threading.Barrier(2, timeout=5)
        stopped = threading.Barrier(2, timeout=5)
        results: dict[str, list[dict[str, Any]]] = {}

        def stream() -> None:
            printer._thread_local.task_id = streamer
            printer.start_recording()
            printer.thinking_callback(True)
            thinking.wait()
            stopped.wait()
            printer.token_callback("reasoning...")
            printer.thinking_callback(False)
            results[streamer] = printer.stop_recording()

        def stop() -> None:
            printer._thread_local.task_id = stopper
            printer.start_recording()
            thinking.wait()
            printer.thinking_callback(False)
            printer.token_callback("partial")
            results[stopper] = printer.stop_recording()
            stopped.wait()

        _run_pair(stream, stop)
        assert _types(results[streamer]) == [
            "thinking_start", "thinking_delta", "thinking_end",
        ]
        assert results[streamer][1]["text"] == "reasoning..."
        assert _types(results[stopper]) == ["thinking_end", "text_delta"]


class TestBashStreamedCrossContamination(unittest.TestCase):
    """Bash ``streamed`` flag must be per-tab.

    Without per-tab bash state, task A's ``bash_stream`` sets
    ``streamed = True`` on the shared ``_BashState``.  Task B's
    ``tool_result`` reads it as ``True`` and suppresses the result
    content (empty string instead of actual content).
    """

    def test_streamed_flag_isolated_between_tabs(self) -> None:
        """Task A streaming bash does not set task B's streamed flag."""
        printer = JsonPrinter()
        barrier = threading.Barrier(2, timeout=5)
        barrier2 = threading.Barrier(2, timeout=5)
        results: dict[str, bool] = {}

        def task_a() -> None:
            printer._thread_local.task_id = "A"
            printer.start_recording()
            with printer._bash_lock:
                printer._bash_state.streamed = True
            barrier.wait()
            barrier2.wait()
            with printer._bash_lock:
                results["A_streamed"] = printer._bash_state.streamed

        def task_b() -> None:
            printer._thread_local.task_id = "B"
            printer.start_recording()
            barrier.wait()
            with printer._bash_lock:
                results["B_streamed"] = printer._bash_state.streamed
            barrier2.wait()

        t_a = threading.Thread(target=task_a, daemon=True)
        t_b = threading.Thread(target=task_b, daemon=True)
        t_a.start()
        t_b.start()
        t_a.join(timeout=5)
        t_b.join(timeout=5)

        assert results["A_streamed"] is True, "Task A set streamed=True"
        assert results["B_streamed"] is False, (
            "Task B's streamed should be False (default), "
            "not contaminated by task A"
        )


class TestBashBufferCrossContamination(unittest.TestCase):
    """Bash buffer must be per-tab.

    Without per-tab bash state, two tasks' bash output gets mixed in
    the shared buffer, producing garbled system_output events.
    """

    def test_buffers_isolated_between_tabs(self) -> None:
        """Task A's bash buffer content does not appear in task B's buffer."""
        printer = JsonPrinter()
        barrier = threading.Barrier(2, timeout=5)
        results: dict[str, list[str]] = {}

        def task_a() -> None:
            printer._thread_local.task_id = "A"
            with printer._bash_lock:
                printer._bash_state.buffer.append("task-A-output")
            barrier.wait()
            with printer._bash_lock:
                results["A_buffer"] = list(printer._bash_state.buffer)

        def task_b() -> None:
            printer._thread_local.task_id = "B"
            with printer._bash_lock:
                printer._bash_state.buffer.append("task-B-output")
            barrier.wait()
            with printer._bash_lock:
                results["B_buffer"] = list(printer._bash_state.buffer)

        t_a = threading.Thread(target=task_a, daemon=True)
        t_b = threading.Thread(target=task_b, daemon=True)
        t_a.start()
        t_b.start()
        t_a.join(timeout=5)
        t_b.join(timeout=5)

        assert results["A_buffer"] == ["task-A-output"], (
            f"Task A buffer should only have its output, got {results['A_buffer']}"
        )
        assert results["B_buffer"] == ["task-B-output"], (
            f"Task B buffer should only have its output, got {results['B_buffer']}"
        )


class _GatedBroadcastPrinter(JsonPrinter):
    """Printer whose ``system_output`` broadcast waits for a release signal."""

    def __init__(self) -> None:
        super().__init__()
        self.in_broadcast = threading.Event()
        self.release = threading.Event()
        self.released_in_time: list[bool] = []

    def broadcast(self, event: dict[str, Any]) -> None:
        """Hold a ``system_output`` send until released, then record it."""
        if event.get("type") == "system_output":
            self.in_broadcast.set()
            self.released_in_time.append(self.release.wait(timeout=5))
        super().broadcast(event)


class TestFlushBashTOCTOU(unittest.TestCase):
    """``_flush_bash`` TOCTOU: capture and broadcast are one critical section.

    Without the fix, after the buffer was captured and the lock was
    released, ``cleanup_task()`` + ``start_recording()`` could slip in
    before ``broadcast()``, causing stale bash text to leak into the new
    recording.  Now ``cleanup_task()`` blocks on the task's
    ``flush_lock`` until the in-flight broadcast has finished.
    """

    def test_stale_text_does_not_leak_into_new_recording(self) -> None:
        """Stale bash text from old turn does not appear in new recording.

        Interleaving:
        1. The flush captures the text and starts broadcasting.
        2. ``cleanup_task()`` + ``start_recording()`` are requested on
           another thread and must block until the broadcast completes.
        3. The broadcast completes BEFORE the new recording starts.
        """
        printer = _GatedBroadcastPrinter()
        printer._thread_local.task_id = "tab1"
        with printer._bash_lock:
            printer._bash_state.buffer.append("stale-from-old-turn")
        bash_state = printer._bash_states["tab1"]
        new_turn: list[list[dict[str, Any]]] = []
        errors: list[BaseException] = []

        def flush() -> None:
            printer._thread_local.task_id = "tab1"
            printer._flush_bash()

        def cleanup_and_record() -> None:
            printer._thread_local.task_id = "tab1"
            printer.cleanup_task("tab1")
            printer.start_recording()
            printer.broadcast({"type": "text_delta", "text": "new-turn-marker"})
            new_turn.append(printer.stop_recording())

        flusher = threading.Thread(target=run_recording, args=(flush, errors), daemon=True)
        cleaner = threading.Thread(
            target=run_recording, args=(cleanup_and_record, errors), daemon=True,
        )
        taking = threading.Event()
        notes = partial(noted_taking, cleaner, bash_state.flush_lock, taking)
        try:
            flusher.start()
            assert printer.in_broadcast.wait(timeout=5)
            with Pause(locked_call.__code__, notes):
                cleaner.start()
                # The cleaner asks for the flush lock while the flusher,
                # held in its broadcast, still owns it.
                assert taking.wait(timeout=5), "cleanup_task() never took the flush lock"
            assert not bash_state.flush_lock.acquire(blocking=False)
            assert cleaner.is_alive(), "cleanup_task() did not wait for the in-flight flush"
        finally:
            printer.release.set()
            for thread in (flusher, cleaner):
                if thread.ident is not None:
                    thread.join(timeout=5)
        assert not flusher.is_alive() and not cleaner.is_alive()
        assert not errors, errors
        assert printer.released_in_time == [True]
        assert len(new_turn) == 1
        assert [(e["type"], e.get("text")) for e in new_turn[0]] == [
            ("text_delta", "new-turn-marker"),
        ]



class TestCleanupTab(unittest.TestCase):
    """``cleanup_task`` removes per-task state to prevent unbounded memory growth."""

    def test_cleanup_drops_bash_state_and_cancels_pending_timer(self) -> None:
        """cleanup_task clears the buffer, cancels the pending flush timer and drops the state."""
        printer = JsonPrinter()
        printer._thread_local.task_id = "tab1"
        timer = threading.Timer(999, _never_called)
        timer.daemon = True
        # Registered before the code under test runs: a regression that
        # leaves the timer pending fails the test without stranding it.
        self.addCleanup(timer.join, 2)
        self.addCleanup(timer.cancel)
        timer.start()
        with printer._bash_lock:
            bash_state = printer._bash_state
            bash_state.buffer.append("data")
            bash_state.timer = timer
        printer.cleanup_task("tab1")
        timer.join(timeout=2)
        assert not timer.is_alive(), "Timer should have been cancelled by cleanup_task"
        assert bash_state.timer is None
        assert bash_state.buffer == []
        assert "tab1" not in printer._bash_states

    def test_cleanup_removes_recording(self) -> None:
        """After cleanup_task, the task's recording is removed from _recordings."""
        printer = JsonPrinter()
        printer._thread_local.task_id = "tab1"
        printer.start_recording()
        assert "tab1" in printer._recordings
        printer.cleanup_task("tab1")
        assert "tab1" not in printer._recordings

    def test_cleanup_does_not_affect_other_tabs(self) -> None:
        """cleanup_task for one task leaves other tasks' state intact."""
        printer = JsonPrinter()

        def setup_tab(task_id: str) -> None:
            printer._thread_local.task_id = task_id
            with printer._bash_lock:
                printer._bash_state.buffer.append(f"data-{task_id}")
            printer.start_recording()
            with printer._lock:
                printer._record_event({"type": "text_delta", "text": "x", "taskId": task_id})

        barrier = threading.Barrier(2, timeout=5)

        def thread_setup(task_id: str) -> None:
            setup_tab(task_id)
            barrier.wait()

        t1 = threading.Thread(target=thread_setup, args=("tab1",), daemon=True)
        t2 = threading.Thread(target=thread_setup, args=("tab2",), daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert "tab1" in printer._bash_states
        assert "tab2" in printer._bash_states
        assert "tab1" in printer._recordings
        assert "tab2" in printer._recordings

        printer.cleanup_task("tab1")

        assert "tab1" not in printer._bash_states
        assert "tab2" in printer._bash_states
        assert "tab1" not in printer._recordings
        assert "tab2" in printer._recordings
        assert printer._bash_states["tab2"].buffer == ["data-tab2"]
        assert len(printer._recordings["tab2"]) == 1

    def test_cleanup_nonexistent_tab_is_noop(self) -> None:
        """cleanup_task for a task that doesn't exist does not raise."""
        printer = JsonPrinter()
        printer.cleanup_task("nonexistent")
        assert "nonexistent" not in printer._bash_states
        assert "nonexistent" not in printer._recordings

    def test_cleanup_after_task_completes_frees_state(self) -> None:
        """Simulates a full lifecycle: task runs, completes, tab is closed.

        After cleanup, no per-task entries remain in _bash_states or _recordings.
        """
        printer = JsonPrinter()
        printer._thread_local.task_id = "tab1"

        printer.start_recording()
        with printer._bash_lock:
            printer._bash_state.buffer.append("output")
            printer._bash_state.streamed = True
        printer.broadcast({"type": "text_delta", "text": "hello"})
        printer.stop_recording()

        assert "tab1" in printer._bash_states

        printer.cleanup_task("tab1")
        assert "tab1" not in printer._bash_states
        assert "tab1" not in printer._recordings


class TestCloseTabServer(unittest.TestCase):
    """_close_tab on AgentServer cleans up the tab's registered
    AgentState and printer subscriptions."""

    def tearDown(self) -> None:
        agent_state.agent_states.clear()

    @staticmethod
    def _make_server() -> Any:
        import os

        os.environ.setdefault("KISS_WORKDIR", "/tmp")
        from kiss.server.server import AgentServer
        return AgentServer()

    @staticmethod
    def _register_idle_state(task_id: str, tab_id: str) -> agent_state.AgentState:
        state = agent_state.AgentState(
            task_id, tab_id=tab_id, server_owned=True,
        )
        agent_state.register(state)
        return state

    def test_close_tab_removes_tab_state(self) -> None:
        """_close_tab unregisters an idle tab's AgentState."""
        server = self._make_server()
        self._register_idle_state("close-1", "tab1")
        assert agent_state.find_by_tab("tab1") is not None
        server._close_tab("tab1")
        assert agent_state.find_by_tab("tab1") is None
        assert agent_state.get("close-1") is None

    def test_close_tab_clears_subscribers(self) -> None:
        """_close_tab removes the tab from every task's subscriber set."""
        server = self._make_server()
        server.printer.subscribe_tab("task-A", "tab1")
        server.printer.subscribe_tab("task-B", "tab1")
        assert "tab1" in server.printer._subscribers["task-A"]
        assert "tab1" in server.printer._subscribers["task-B"]
        server._close_tab("tab1")
        assert "task-A" not in server.printer._subscribers
        assert "task-B" not in server.printer._subscribers

    def test_close_tab_skips_active_task(self) -> None:
        """_close_tab does not remove a state that has an active task."""
        server = self._make_server()
        state = self._register_idle_state("close-2", "tab1")
        state.is_task_active = True
        server._close_tab("tab1")
        assert agent_state.get("close-2") is state
        assert state.frontend_closed is True

    def test_close_tab_skips_merging_tab(self) -> None:
        """_close_tab does not remove a state that is in a merge review."""
        server = self._make_server()
        state = self._register_idle_state("close-3", "tab1")
        state.is_merging = True
        server._close_tab("tab1")
        assert agent_state.get("close-3") is state
        assert state.frontend_closed is True

    def test_close_tab_nonexistent_is_noop(self) -> None:
        """_close_tab for an unknown tab_id does not raise."""
        server = self._make_server()
        server._close_tab("nonexistent")

    def test_cmd_close_tab_dispatches(self) -> None:
        """The closeTab command dispatches to _close_tab."""
        server = self._make_server()
        self._register_idle_state("close-4", "tab1")
        assert agent_state.find_by_tab("tab1") is not None
        server._handle_command({"type": "closeTab", "tabId": "tab1"})
        assert agent_state.find_by_tab("tab1") is None


if __name__ == "__main__":
    unittest.main()
