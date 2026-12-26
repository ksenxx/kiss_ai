# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for multi-tab tabId routing in the daemon.

Verifies that userAnswer, error, stop, askUser, and merge events are
correctly routed to the right tab when multiple tabs are active
concurrently.  No mocks — uses real AgentServer instances with captured
broadcast output.  Task state lives in the task-id-keyed
:mod:`kiss.server.agent_state` registry.

Moved from ``kiss.tests.webapp.test_server_tabs`` because the
dependency closure of every test here touches only kiss.core,
kiss.agents.sorcar and kiss.server; the ``media/main.js`` clearChat
static checks stayed behind in tests/webapp.
"""

import queue
import threading
import time
import unittest
from collections.abc import Callable
from functools import partial
from typing import Any

from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import (
    StopWatchdogProbe,
    join_run_workers,
    make_capturing_server,
)
from kiss.tests.server.pause import Pause


def _register_state(
    task_id: str,
    tab_id: str = "",
    *,
    with_queue: bool = False,
) -> agent_state.AgentState:
    """Register a server-owned AgentState for a test tab/task."""
    state = agent_state.AgentState(
        task_id,
        tab_id=tab_id,
        server_owned=True,
    )
    if with_queue:
        state.user_answer_queue = queue.Queue(maxsize=1)
    agent_state.register(state)
    return state


def _call_as_task(
    server: AgentServer,
    task_id: str | None,
    stop: threading.Event,
    call: Callable[[], Any],
    outcome: list[Any],
) -> None:
    """Bind this thread to *task_id* and *stop* as a task thread, then record *call*'s outcome.

    *outcome* receives what *call* returned, or the exception it raised.
    """
    server.printer._thread_local.task_id = task_id
    server.printer._thread_local.stop_event = stop
    try:
        outcome.append(call())
    except BaseException as exc:  # noqa: BLE001 - asserted by the test
        outcome.append(exc)


def _gated_worker(ready: threading.Event, release: threading.Event) -> None:
    """A task worker that is running until *release* is set."""
    ready.set()
    release.wait(30)


def _held_noting_thread(
    printer: JsonPrinter, threads: list[threading.Thread], frame_locals: dict[str, Any],
) -> bool:
    """Hold a thread flushing *printer*, noted in *threads*: a *matching* of :class:`Pause`.

    Another printer's flush (a timer of another test) goes on untouched.
    """
    if frame_locals.get("self") is not printer:
        return False
    threads.append(threading.current_thread())
    return True


class _ServerTestCase(unittest.TestCase):
    """A capturing server per test; the agent-state registry is left empty."""

    def setUp(self) -> None:
        self.server, self.events = make_capturing_server()

    def tearDown(self) -> None:
        with agent_state.STATE_LOCK:
            agent_state.agent_states.clear()

    def _start_task_call(
        self, task_id: str | None, stop: threading.Event, call: Callable[[], Any],
    ) -> tuple[threading.Thread, list[Any]]:
        """Run *call* on a daemon task thread of *task_id* (:func:`_call_as_task`)."""
        outcome: list[Any] = []
        worker = threading.Thread(
            target=_call_as_task, args=(self.server, task_id, stop, call, outcome), daemon=True,
        )
        worker.start()
        return worker, outcome

    def _end_task_call(self, worker: threading.Thread, stop: threading.Event) -> None:
        """Stop *worker*'s wait and assert it ended within a bound."""
        stop.set()
        worker.join(10)
        assert not worker.is_alive(), "the task thread never returned"


class TestUserAnswerRouting(_ServerTestCase):
    """userAnswer commands are delivered to the correct task's queue."""

    def test_answer_reaches_correct_tab_queue(self) -> None:
        """Answer with tabId=2 goes to tab 2's task queue, not tab 1's."""
        s1 = _register_state("task-1", "1", with_queue=True)
        s2 = _register_state("task-2", "2", with_queue=True)
        q1, q2 = s1.user_answer_queue, s2.user_answer_queue
        assert q1 is not None and q2 is not None

        self.server._handle_command({"type": "userAnswer", "answer": "hello", "tabId": "2"})

        assert q2.get_nowait() == "hello"
        assert q1.empty()

    def test_answer_for_no_live_tab_is_dropped(self) -> None:
        """An answer with no, an empty or an unknown tabId reaches no task's queue."""
        s1 = _register_state("task-1", "1", with_queue=True)
        q1 = s1.user_answer_queue
        assert q1 is not None
        for routing in ({}, {"tabId": ""}, {"tabId": "99"}):
            with self.subTest(routing=routing):
                self.server._handle_command({"type": "userAnswer", "answer": "hi", **routing})
                assert q1.empty()

    def test_stale_answer_drained_before_new_one(self) -> None:
        """A stale answer in the queue is drained before the new answer is put."""
        s3 = _register_state("task-3", "3", with_queue=True)
        q = s3.user_answer_queue
        assert q is not None
        q.put("stale")

        self.server._handle_command({"type": "userAnswer", "answer": "fresh", "tabId": "3"})

        assert q.get_nowait() == "fresh"


class TestAwaitUserResponse(_ServerTestCase):
    """_await_user_response blocks on the current task's queue."""

    def test_reads_from_task_queue(self) -> None:
        """_await_user_response returns the answer queued for the task."""
        state = _register_state("5", "5", with_queue=True)
        q = state.user_answer_queue
        assert q is not None
        self.server.printer.subscribe_tab("5", "5")
        q.put("the answer")
        stop = threading.Event()
        worker, outcome = self._start_task_call(
            "5", stop, partial(self.server._await_user_response, q),
        )
        try:
            worker.join(10)
            assert outcome == ["the answer"]
        finally:
            self._end_task_call(worker, stop)

    def test_raises_on_stop_event(self) -> None:
        """_await_user_response raises KeyboardInterrupt when stop is set."""
        state = _register_state("6", "6", with_queue=True)
        self.server.printer.subscribe_tab("6", "6")
        stop = threading.Event()
        stop.set()
        worker, outcome = self._start_task_call(
            "6", stop, partial(self.server._await_user_response, state.user_answer_queue),
        )
        self._end_task_call(worker, stop)
        assert len(outcome) == 1 and isinstance(outcome[0], KeyboardInterrupt)

    def test_no_task_id_raises_keyboard_interrupt(self) -> None:
        """Without a task_id there is no queue — KeyboardInterrupt."""
        stop = threading.Event()
        worker, outcome = self._start_task_call(
            None, stop, partial(self.server._ask_user_question, "anyone?"),
        )
        self._end_task_call(worker, stop)
        assert len(outcome) == 1 and isinstance(outcome[0], KeyboardInterrupt)


class TestTabIdInjection(unittest.TestCase):
    """Events broadcast from a task thread get tabId auto-injected."""

    def test_broadcast_injects_tabid_from_thread_local(self) -> None:
        """When thread-local task_id is set, broadcast adds tabId to events."""
        printer = MemoryPrinter()
        printer._thread_local.task_id = "7"
        printer.subscribe_tab("7", "7")

        printer.broadcast({"type": "askUser", "question": "What?"})

        assert len(printer.emitted) == 1
        assert printer.emitted[0]["tabId"] == "7"
        assert printer.emitted[0]["type"] == "askUser"

    def test_broadcast_does_not_overwrite_explicit_tabid(self) -> None:
        """If event already has tabId, broadcast does not overwrite it."""
        printer = MemoryPrinter()
        printer._thread_local.task_id = "7"

        printer.broadcast({"type": "error", "text": "oops", "tabId": "3"})

        assert len(printer.emitted) == 1
        assert printer.emitted[0]["tabId"] == "3"


class TestStopRouting(_ServerTestCase):
    """Stop commands target the correct tab(s)."""

    def setUp(self) -> None:
        super().setUp()
        self.release = threading.Event()
        self.workers: list[threading.Thread] = []

    def tearDown(self) -> None:
        self.release.set()
        for worker in self.workers:
            worker.join(10)
        super().tearDown()
        assert not any(w.is_alive() for w in self.workers), "a task worker never ended"

    def _running_state(self, task_id: str, tab_id: str) -> agent_state.AgentState:
        """Register a state whose task worker runs until the test's release."""
        ready = threading.Event()
        worker = threading.Thread(target=_gated_worker, args=(ready, self.release), daemon=True)
        state = _register_state(task_id, tab_id)
        state.stop_event = threading.Event()
        state.task_thread = worker
        self.workers.append(worker)
        worker.start()
        assert ready.wait(10), "a task worker never started"
        return state

    def test_stop_with_tabid_only_stops_that_tab(self) -> None:
        """Stop with tabId=1 sets only tab 1's task stop event."""
        s1 = self._running_state("task-1", "1")
        s2 = self._running_state("task-2", "2")
        ev1, ev2 = s1.stop_event, s2.stop_event
        assert ev1 is not None and ev2 is not None

        with StopWatchdogProbe(self.workers[0]) as watchdog:
            self.server._handle_command({"type": "stop", "tabId": "1"})

            assert ev1.is_set()
            assert not ev2.is_set()
            self.release.set()
            assert watchdog.join(15), "the Stop watchdog outlived its worker"

    def test_stop_without_tabid_is_noop(self) -> None:
        """Stop with no tabId is a no-op (C4 fix).

        A missing tabId from the frontend silently does nothing rather
        than stopping every task.
        """
        s1 = self._running_state("task-1", "1")
        s2 = self._running_state("task-2", "2")

        self.server._handle_command({"type": "stop"})

        assert s1.stop_event is not None and not s1.stop_event.is_set()
        assert s2.stop_event is not None and not s2.stop_event.is_set()


class TestConcurrentTabs(_ServerTestCase):
    """Two tasks on different tabs run concurrently without interference."""

    def test_two_tabs_run_concurrently(self) -> None:
        """Tasks on tab 1 and tab 2 run simultaneously."""
        earlier = set(threading.enumerate())
        barrier = threading.Barrier(2, timeout=5)
        done = [False, False]

        def slow_run(cmd: dict) -> None:
            tab = cmd.get("tabId", "")
            idx = 0 if tab == "1" else 1
            barrier.wait()
            done[idx] = True

        self.server._run_task_inner = slow_run  # type: ignore[assignment]

        try:
            self.server._handle_command({
                "type": "run", "prompt": "task1", "model": "m", "tabId": "1",
            })
            self.server._handle_command({
                "type": "run", "prompt": "task2", "model": "m", "tabId": "2",
            })
        finally:
            join_run_workers(earlier, 10)

        assert done[0] and done[1], f"Both tasks should have run: {done}"

    def test_duplicate_run_on_same_tab_injects_instead_of_dropping(
        self,
    ) -> None:
        """A second run on the same tab while the first is still running
        must NOT start a second task — but it must NOT silently discard
        the user's text either.  The prompt is injected into the running
        task's ``pending_user_messages`` (and echoed back as a ``prompt``
        event), exactly like an ``appendUserMessage``.

        This is the fix for "input ignored during the task" after a
        close+reopen: a re-opened chat page can momentarily still believe
        the task is idle and send the typed text as a ``submit`` (→
        ``run``); the daemon — the source of truth for whether a task is
        live — injects it rather than dropping it.  There must still be
        no error broadcast and no second task thread.
        """
        earlier = set(threading.enumerate())
        started = threading.Event()
        release = threading.Event()
        call_count = [0]

        def slow_run(cmd: dict) -> None:
            call_count[0] += 1
            state = agent_state.get(cmd.get("_state_key", ""))
            assert state is not None
            state.is_task_active = True
            started.set()
            release.wait(30)
            # The agent's pre-step hook takes the steering message: none is
            # left over for the run's cleanup to re-submit as a new run.
            with agent_state.STATE_LOCK:
                state.pending_user_messages.clear()
                state.pending_user_attachments.clear()

        self.server._run_task_inner = slow_run  # type: ignore[assignment]

        try:
            self.server._handle_command({
                "type": "run", "prompt": "task1", "model": "m", "tabId": "1",
            })
            assert started.wait(10), "the first run never started"

            events_before = len(self.events)
            self.server._handle_command({
                "type": "run", "prompt": "task2", "model": "m", "tabId": "1",
            })

            new_events = self.events[events_before:]
            assert all(e.get("type") != "error" for e in new_events)
            assert call_count[0] == 1
            state = agent_state.find_by_tab("1")
            assert state is not None
            assert state.pending_user_messages == ["task2"]
            echoes = [
                e
                for e in new_events
                if e.get("type") == "prompt"
                and e.get("tabId") == "1"
                and e.get("text") == "task2"
            ]
            assert len(echoes) == 1
        finally:
            release.set()
            join_run_workers(earlier, 10)
        assert call_count[0] == 1, "the taken message was run again"
        assert state.task_thread is None


class TestRunTaskStatusBroadcast(_ServerTestCase):
    """_run_task always brackets execution with status events."""

    def test_status_running_true_then_false(self) -> None:
        """_run_task broadcasts running=true then running=false."""
        def noop_inner(cmd: dict) -> None:
            pass

        self.server._run_task_inner = noop_inner  # type: ignore[assignment]

        self.server._run_task({"tabId": "1", "prompt": "x", "model": "m"})

        status_events = [e for e in self.events if e["type"] == "status"]
        assert len(status_events) >= 2
        assert status_events[0]["running"] is True
        assert status_events[-1]["running"] is False

    def test_status_false_even_on_exception(self) -> None:
        """_run_task broadcasts running=false even when inner raises."""
        def failing_inner(cmd: dict) -> None:
            raise RuntimeError("boom")

        self.server._run_task_inner = failing_inner  # type: ignore[assignment]

        t = threading.Thread(
            target=self.server._run_task,
            args=({"tabId": "2", "prompt": "x", "model": "m"},),
            daemon=True,
        )
        t.start()
        t.join(timeout=10)
        assert not t.is_alive()

        status_events = [e for e in self.events if e["type"] == "status"]
        assert status_events[-1]["running"] is False

    def test_run_task_cleans_up_thread_state(self) -> None:
        """After _run_task, the task state's thread/stop/queue are cleared."""
        def noop_inner(cmd: dict) -> None:
            pass

        self.server._run_task_inner = noop_inner  # type: ignore[assignment]
        state = _register_state("task-3", "3", with_queue=True)
        state.stop_event = threading.Event()
        state.task_thread = threading.current_thread()
        state.is_task_active = True

        self.server._run_task({
            "tabId": "3",
            "prompt": "x",
            "model": "m",
            "_state_key": "task-3",
        })

        assert state.task_thread is None
        assert state.stop_event is None
        assert state.user_answer_queue is None
        assert state.is_task_active is False


class TestAskUserQuestion(_ServerTestCase):
    """_ask_user_question broadcasts askUser and blocks for answer."""

    def test_ask_user_broadcasts_question(self) -> None:
        """The question is broadcast once and the user's answer is its result."""
        state = _register_state("8", "8", with_queue=True)
        state.is_task_active = True
        self.server.printer.subscribe_tab("8", "8")
        stop = threading.Event()
        worker, outcome = self._start_task_call(
            "8", stop, partial(self.server._ask_user_question, "Continue?"),
        )
        try:
            deadline = time.monotonic() + 10
            while not any(e["type"] == "askUser" for e in list(self.events)):
                assert time.monotonic() < deadline, "the question was never broadcast"
                assert worker.is_alive(), f"the ask ended unasked: {outcome}"
                time.sleep(0.01)
            self.server._handle_command({"type": "userAnswer", "answer": "yes", "tabId": "8"})
            worker.join(10)
        finally:
            self._end_task_call(worker, stop)

        asks = [e for e in self.events if e["type"] == "askUser"]
        assert len(asks) == 1
        assert asks[0]["question"] == "Continue?"
        assert outcome == ["yes"]


class TestBashFlushTimerTabId(unittest.TestCase):
    """The 0.1s bash flush timer delivers a task's output to the tabs subscribed to it."""

    def test_timer_flush_reaches_the_subscribed_tab_once(self) -> None:
        """Buffered bash output is flushed by the timer thread, once, with both ids.

        The timer's flush is held at its entry until the second fragment
        is buffered: that fragment joins the armed timer's text.
        """
        printer = MemoryPrinter()
        printer._thread_local.task_id = "99"
        printer.subscribe_tab("99", "tab-99")
        with printer._bash_lock:
            # No fragment is flushed inline: every one waits for the timer.
            printer._bash_state.last_flush = time.monotonic() + 3600
        flushers: list[threading.Thread] = []
        hold = Pause(
            JsonPrinter._flush_bash_state.__code__,
            partial(_held_noting_thread, printer, flushers),
        )
        with hold:
            try:
                printer.print("chunk1\n", type="bash_stream")
                assert hold.paused.wait(10), "the timer never flushed"
                printer.print("chunk2\n", type="bash_stream")
            finally:
                hold.release()
                for flusher in flushers:
                    flusher.join(10)
        assert not hold.expired
        assert len(flushers) == 1 and flushers[0] is not threading.current_thread()
        assert not flushers[0].is_alive()
        assert [{k: v for k, v in e.items() if k != "ts"} for e in printer.emitted] == [
            {"type": "system_output", "text": "chunk1\nchunk2\n", "taskId": "99",
             "tabId": "tab-99"},
        ]


class TestRecordingIsolation(unittest.TestCase):
    """Recording captures all broadcast events (no owner filtering needed
    with per-task processes — each process has its own printer)."""

    def test_recording_captures_own_tab_events(self) -> None:
        """Recording captures events for the current tab (per-tab isolation)."""
        printer = MemoryPrinter()
        printer._thread_local.task_id = "1"

        printer.start_recording()

        printer.broadcast({"type": "tool_call", "name": "Read"})
        printer.broadcast({"type": "tool_result", "content": "ok"})
        printer.broadcast({"type": "prompt", "text": "global event"})

        events = printer.stop_recording()

        types = [e["type"] for e in events]
        assert types == ["tool_call", "tool_result", "prompt"]

    def test_stop_recording_clears_state(self) -> None:
        """stop_recording removes the tab's recording entry."""
        printer = JsonPrinter()
        printer._thread_local.task_id = "rec-1"
        printer.start_recording()
        key = printer._task_key()
        assert key in printer._recordings
        printer.stop_recording()
        assert key not in printer._recordings


class TestSelectedModelIsolation(_ServerTestCase):
    """S7 fix: selected model is per-tab, not global."""

    def setUp(self) -> None:
        super().setUp()
        # A pick is kept with its tab in the tab registry.
        for tab in ("1", "2"):
            self.server._handle_command({"type": "openTab", "tabId": tab})

    def tearDown(self) -> None:
        super().tearDown()
        for tab in ("1", "2"):
            self.server._handle_command({"type": "closeTab", "tabId": tab})

    def test_select_model_on_one_tab_does_not_affect_other(self) -> None:
        """Changing model on tab 1 leaves tab 2's pinned model unchanged."""
        self.server._handle_command({
            "type": "selectModel",
            "model": "model-b",
            "tabId": "2",
        })
        self.server._handle_command({
            "type": "selectModel",
            "model": "gpt-4o",
            "tabId": "1",
        })
        assert self.server._tab_model("1") == "gpt-4o"
        assert self.server._tab_model("2") == "model-b"

    def test_select_model_leaves_the_default_of_new_tabs_alone(self) -> None:
        """A pick is its tab's alone: a tab that never picked stays on the default model."""
        default = self.server._tab_model("99")
        self.server._handle_command({
            "type": "selectModel",
            "model": "gpt-4o",
            "tabId": "1",
        })
        assert self.server._tab_model("1") == "gpt-4o"
        assert self.server._tab_model("99") == default == self.server._default_model != "gpt-4o"


class TestBashBufferIsolation(unittest.TestCase):
    """S11 fix: bash buffer is per-tab, not shared."""

    def test_bash_state_exists(self) -> None:
        """Printer has a single _bash_state instance."""
        bs = JsonPrinter()._bash_state
        assert bs.buffer == []
        assert bs.timer is None
        assert bs.streamed is False

    def test_offsets_default_to_zero(self) -> None:
        """tokens_offset, budget_offset, steps_offset default to 0."""
        printer = JsonPrinter()
        assert printer.tokens_offset == 0
        assert printer.budget_offset == 0.0
        assert printer.steps_offset == 0
