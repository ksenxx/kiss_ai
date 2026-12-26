# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the ``interruptTool`` server command.

The tool-call panel's Stop button sends ``{"type": "interruptTool",
"tabId", "toolName"}``.  The daemon resolves the tab to its running
task (own state or viewer subscription), interrupts ONLY the tool call
that task's thread is running, and answers with ``tool_interrupt_ack``.
The task itself keeps running.

Real ``AgentServer``, real agent-state registry, real task thread
through ``_run_task`` with a scripted ``agent.run`` that performs a
registered tool call exactly the way ``KISSAgent._execute_tool`` does.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import unittest
import uuid
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

from kiss.agents.sorcar import local_endpoint
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core import tool_interrupt
from kiss.core.tool_interrupt import (
    USER_INTERRUPTED_MESSAGE,
    ToolCallInterrupted,
    end_tool_call,
    new_tool_call,
    register_tool_call,
    unregister_tool_call,
)
from kiss.server import agent_state
from kiss.server.sorcar import API
from kiss.tests.conftest import source_pinned_env
from kiss.tests.server.conftest import stop_task
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    LocalDaemonTestCase,
    OfflineFastModel,
    StandInModelServer,
    finish_response,
    request_text,
    tool_call_response,
)


def _make_server() -> Any:
    os.environ.setdefault("KISS_WORKDIR", "/tmp")
    from kiss.server.server import AgentServer

    return AgentServer()


def _capture(server: Any) -> tuple[list[dict[str, Any]], threading.Lock]:
    events: list[dict[str, Any]] = []
    lock = threading.Lock()
    orig = server.printer.broadcast

    def capture(e: dict[str, Any]) -> None:
        with lock:
            events.append(dict(e))
        orig(e)

    server.printer.broadcast = capture
    return events, lock


def _run_tool(name: str, body: Callable[[], object]) -> str:
    """Run *body* as a registered tool call, the way ``_execute_tool`` does."""
    token = new_tool_call(name)
    register_tool_call(token)
    try:
        try:
            result = str(body())
            end_tool_call(token)
            return result
        except ToolCallInterrupted:
            return USER_INTERRUPTED_MESSAGE
    finally:
        unregister_tool_call(token)


def _unregister(state: agent_state.AgentState) -> None:
    """Test cleanup, added right after ``register``: drop *state* under its current id."""
    agent_state.unregister(state.task_id, state)


def _end_task(server: Any, state: agent_state.AgentState, thread: threading.Thread) -> None:
    """Test cleanup of a started task: stop it if a failed test left it running, join it."""
    if thread.is_alive():
        stop_task(server, state.tab_id)
    thread.join(30)
    assert not thread.is_alive(), f"task {state.task_id} still running"


def _start_task(
    test: unittest.TestCase,
    server: Any,
    task_id: str,
    tab_id: str,
    tool_name: str,
    body: Callable[[], object],
) -> tuple[agent_state.AgentState, threading.Thread, threading.Event, dict[str, Any]]:
    """Run a task whose scripted agent performs one tool call *body*.

    The stubbed ``run`` performs the tool call (recording its result),
    then returns a normal result string — so a successful interrupt
    shows up as the task FINISHING with the interrupt message, not as a
    stopped task.  The tool call's token is in the box as ``token``
    when the returned event is set; *test* stops and joins the task in
    its cleanup.
    """
    agent = ChatSorcarAgent("Sorcar")
    state = agent_state.AgentState(
        task_id,
        agent=agent,
        tab_id=tab_id,
        server_owned=True,
        stop_event=threading.Event(),
    )
    state.user_answer_queue = queue.Queue()
    tool_started = threading.Event()
    box: dict[str, Any] = {}

    def scripted_run(**kwargs: Any) -> str:
        # What ChatSorcarAgent.run does once its task row exists: bind
        # the printer's thread-local task id so the task's state (and
        # its user-answer queue) resolve from this thread.
        server.printer._thread_local.task_id = task_id

        def guarded_body() -> object:
            box["token"] = tool_interrupt.current_tool_call()
            tool_started.set()
            return body()

        try:
            box["tool_result"] = _run_tool(tool_name, guarded_body)
        finally:
            server.printer._thread_local.task_id = ""
        return "success: true\nsummary: " + str(box["tool_result"])

    agent.run = scripted_run  # type: ignore[assignment]
    agent_state.register(state)
    test.addCleanup(_unregister, state)
    thread = threading.Thread(
        target=server._run_task,
        args=({"type": "run", "prompt": "tool task", "tabId": tab_id},),
        daemon=True,
    )
    state.task_thread = thread
    thread.start()
    test.addCleanup(_end_task, server, state, thread)
    return state, thread, tool_started, box


def _spin(seconds: float) -> str:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        pass
    return "spin completed"


def _acks(events: list[dict[str, Any]], lock: threading.Lock) -> list[dict[str, Any]]:
    with lock:
        return [e for e in events if e.get("type") == "tool_interrupt_ack"]


def _asked(events: list[dict[str, Any]], lock: threading.Lock, question: str) -> bool:
    """Wait up to 10 s for the ``askUser`` frame of *question*; return whether it came.

    The frame is broadcast after the question is recorded as pending,
    under the same lock, right before the task thread waits for its answer.
    """
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with lock:
            if any(e.get("type") == "askUser" and e.get("question") == question for e in events):
                return True
        time.sleep(0.01)
    return False


class TestInterruptToolCommand(unittest.TestCase):
    """``interruptTool`` stops the tool call, not the task."""

    def test_command_is_in_the_api_catalog(self) -> None:
        self.assertIn("interruptTool", API)
        self.assertEqual(API["interruptTool"].required, ("tabId",))
        self.assertEqual(API["interruptTool"].handler, "forward")

    def test_interrupt_from_own_tab_returns_message_and_task_finishes(self) -> None:
        server = _make_server()
        events, lock = _capture(server)
        state, thread, started, box = _start_task(
            self, server, "it-task-1", "it-tab-1", "slow", lambda: _spin(30),
        )
        self.assertTrue(started.wait(10), "tool never started")
        t0 = time.monotonic()
        server._cmd_interrupt_tool({"tabId": "it-tab-1", "toolName": "slow"})
        thread.join(30)
        self.assertFalse(thread.is_alive(), "task thread still running")
        self.assertLess(time.monotonic() - t0, 15, "tool call was not cut short")
        self.assertEqual(box["tool_result"], USER_INTERRUPTED_MESSAGE)
        acks = _acks(events, lock)
        self.assertEqual(len(acks), 1)
        self.assertEqual(acks[0]["accepted"], True)
        self.assertEqual(acks[0]["tabId"], "it-tab-1")
        with lock:
            types = [e.get("type") for e in events]
        # The TASK was not stopped: it ran to its own result.
        self.assertNotIn("task_stopped", types)
        self.assertIn("task_done", types)

    def test_wrong_tool_name_is_rejected_and_tool_runs_on(self) -> None:
        server = _make_server()
        events, lock = _capture(server)
        release = threading.Event()

        def held() -> str:
            return "released" if release.wait(30) else "never released"

        _state, thread, started, box = _start_task(
            self, server, "it-task-2", "it-tab-2", "quick", held,
        )
        self.addCleanup(release.set)
        self.assertTrue(started.wait(10))
        # The tool is still running (held): only its name can refuse the Stop.
        server._cmd_interrupt_tool({"tabId": "it-tab-2", "toolName": "Bash"})
        acks = _acks(events, lock)
        self.assertEqual([a["accepted"] for a in acks], [False])
        release.set()
        thread.join(30)
        self.assertEqual(box["tool_result"], "released")

    def test_non_string_tool_name_matches_any_running_tool(self) -> None:
        server = _make_server()
        events, lock = _capture(server)
        _state, thread, started, box = _start_task(
            self, server, "it-task-3", "it-tab-3", "anything", lambda: _spin(30),
        )
        self.assertTrue(started.wait(10))
        server._cmd_interrupt_tool({"tabId": "it-tab-3", "toolName": 42})
        thread.join(30)
        self.assertEqual(box["tool_result"], USER_INTERRUPTED_MESSAGE)
        self.assertEqual([a["accepted"] for a in _acks(events, lock)], [True])

    def test_call_id_names_exactly_one_call(self) -> None:
        server = _make_server()
        events, lock = _capture(server)
        _state, thread, started, box = _start_task(
            self, server, "it-task-8", "it-tab-8", "slow", lambda: _spin(30),
        )
        self.assertTrue(started.wait(10))
        token = box["token"]
        self.assertIsNotNone(token)
        # The wrong call id (a click on an earlier panel of the same
        # tool) is rejected ...
        server._cmd_interrupt_tool(
            {"tabId": "it-tab-8", "toolName": "slow", "callId": token.call_id - 1, "connId": "c-8"},
        )
        # ... and its rejection names the call, for its sender alone: it
        # gives back that panel's Stop only, not one another click still
        # waits on.
        self.assertEqual(
            [(a["accepted"], a.get("callId"), a.get("connId")) for a in _acks(events, lock)],
            [(False, token.call_id - 1, "c-8")],
        )
        server._cmd_interrupt_tool(
            {"tabId": "it-tab-8", "toolName": "slow", "callId": token.call_id},
        )
        thread.join(30)
        self.assertEqual(box["tool_result"], USER_INTERRUPTED_MESSAGE)
        self.assertEqual([a["accepted"] for a in _acks(events, lock)], [False, True])

    def test_interrupt_from_a_viewer_tab_resolves_the_source_task(self) -> None:
        server = _make_server()
        events, lock = _capture(server)
        _state, thread, started, box = _start_task(
            self, server, "it-task-4", "it-src-4", "slow", lambda: _spin(30),
        )
        self.assertTrue(started.wait(10))
        self.assertIsNone(agent_state.find_by_tab("it-viewer-4"))
        server.printer.subscribe_tab("it-task-4", "it-src-4")
        server.printer.subscribe_tab("it-task-4", "it-viewer-4")
        server._cmd_interrupt_tool({"tabId": "it-viewer-4", "toolName": "slow"})
        thread.join(30)
        self.assertEqual(box["tool_result"], USER_INTERRUPTED_MESSAGE)
        acks = _acks(events, lock)
        self.assertEqual(len(acks), 1)
        self.assertTrue(acks[0]["accepted"])
        self.assertEqual(acks[0]["tabId"], "it-viewer-4")

    def test_no_running_task_and_missing_tab_id(self) -> None:
        server = _make_server()
        events, lock = _capture(server)
        server._cmd_interrupt_tool({"tabId": "nobody-home", "toolName": "Bash"})
        acks = _acks(events, lock)
        self.assertEqual(len(acks), 1)
        self.assertFalse(acks[0]["accepted"])
        self.assertEqual(acks[0]["tabId"], "nobody-home")
        server._cmd_interrupt_tool({"toolName": "Bash"})
        self.assertEqual(len(_acks(events, lock)), 1, "a tab-less command is ignored")

    def test_task_between_tool_calls_is_rejected(self) -> None:
        """A running task that is NOT inside a tool call cannot be hit."""
        server = _make_server()
        events, lock = _capture(server)
        release = threading.Event()
        agent = ChatSorcarAgent("Sorcar")
        state = agent_state.AgentState(
            "it-task-5", agent=agent, tab_id="it-tab-5", server_owned=True,
            stop_event=threading.Event(),
        )
        state.user_answer_queue = queue.Queue()
        entered = threading.Event()

        def idle_run(**kwargs: Any) -> str:
            entered.set()
            release.wait(10)
            return "success: true\nsummary: idle"

        agent.run = idle_run  # type: ignore[assignment]
        agent_state.register(state)
        self.addCleanup(_unregister, state)
        thread = threading.Thread(
            target=server._run_task,
            args=({"type": "run", "prompt": "idle", "tabId": "it-tab-5"},),
            daemon=True,
        )
        state.task_thread = thread
        thread.start()
        self.addCleanup(_end_task, server, state, thread)
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(10))
        server._cmd_interrupt_tool({"tabId": "it-tab-5", "toolName": ""})
        self.assertEqual([a["accepted"] for a in _acks(events, lock)], [False])
        release.set()
        thread.join(30)
        with lock:
            types = [e.get("type") for e in events]
        self.assertIn("task_done", types)
        self.assertNotIn("task_stopped", types)

    def test_interrupting_ask_user_question_closes_the_modal(self) -> None:
        """The answer wait is a C-level ``queue.get``: the tool's event wakes it."""
        server = _make_server()
        events, lock = _capture(server)

        def ask() -> str:
            return str(server._ask_user_question("Which colour?"))

        state, thread, started, box = _start_task(
            self, server, "it-task-6", "it-tab-6", "ask_user_question", ask,
        )
        self.assertTrue(started.wait(10))
        self.assertTrue(_asked(events, lock, "Which colour?"))
        self.assertEqual(state.pending_ask_question, "Which colour?")
        server.printer.subscribe_tab("it-task-6", "it-tab-6")
        server._cmd_interrupt_tool({"tabId": "it-tab-6", "toolName": "ask_user_question"})
        thread.join(30)
        self.assertFalse(thread.is_alive())
        self.assertEqual(box["tool_result"], USER_INTERRUPTED_MESSAGE)
        self.assertEqual(state.pending_ask_question, "")
        with lock:
            done = [e for e in events if e.get("type") == "askUserDone"]
            types = [e.get("type") for e in events]
        self.assertEqual([d["tabId"] for d in done], ["it-tab-6"])
        self.assertIn("task_done", types)
        self.assertNotIn("task_stopped", types)

    def test_interrupted_question_closes_before_the_next_one_opens(self) -> None:
        """An ``askUserDone`` names no question: sent late, it closes the next one."""
        server = _make_server()
        events, lock = _capture(server)
        second_asked = threading.Event()
        deliver = server.printer.broadcast

        def hold_ack_until_second_question(event: dict[str, Any]) -> None:
            # The command thread, held between its interrupt and what it
            # sends next for as long as the task thread needs to ask again.
            if event.get("type") == "tool_interrupt_ack":
                second_asked.wait(5)
            deliver(event)
            if event.get("question") == "Second?":
                second_asked.set()

        server.printer.broadcast = hold_ack_until_second_question

        def ask_twice() -> str:
            try:
                server._ask_user_question("First?")
            except ToolCallInterrupted:
                pass
            # The agent's next step: another question, its own tool call.
            return _run_tool(
                "ask_user_question", lambda: server._ask_user_question("Second?"),
            )

        state, thread, started, box = _start_task(
            self, server, "it-task-9", "it-tab-9", "ask_user_question", ask_twice,
        )
        self.assertTrue(started.wait(10))
        self.assertTrue(_asked(events, lock, "First?"))
        server.printer.subscribe_tab("it-task-9", "it-tab-9")
        server._cmd_interrupt_tool({"tabId": "it-tab-9", "toolName": "ask_user_question"})
        self.assertTrue(second_asked.is_set(), "the task never asked again")
        with lock:
            asks = [
                (e["type"], e.get("question"))
                for e in events
                if e.get("type") in ("askUser", "askUserDone")
            ]
        self.assertEqual(
            asks, [("askUser", "First?"), ("askUserDone", None), ("askUser", "Second?")],
        )
        self.assertEqual(state.pending_ask_question, "Second?")
        server._cmd_user_answer({"tabId": "it-tab-9", "answer": "blue"})
        thread.join(30)
        self.assertFalse(thread.is_alive())
        self.assertEqual(box["tool_result"], "blue")

    def test_stop_as_the_answer_queue_is_locked_strands_no_later_question(self) -> None:
        """A Stop raised as the answer queue's lock was taken left it held (gh-74174).

        The task's next question then waited for that lock for good,
        inside ``STATE_LOCK``.  A stranded lock cannot be freed safely
        from outside, so the scenario runs in a child process that a
        bounded wait kills instead.
        """
        child = subprocess.run(
            [sys.executable, "-c", _STRANDED_QUEUE_CHILD],
            capture_output=True, text=True, timeout=120, env=source_pinned_env(),
        )
        self.assertEqual(child.returncode, 0, child.stderr[-4000:])
        self.assertEqual(child.stdout.splitlines()[-1:], ["blue"], child.stderr[-4000:])

    def test_question_of_an_already_stopped_call_is_never_shown(self) -> None:
        """A Stop accepted before the question opens finds nothing to close: none may open."""
        server = _make_server()
        events, lock = _capture(server)
        stopped = threading.Event()

        def ask_after_stop() -> str:
            stopped.wait(10)
            return str(server._ask_user_question("Too late?"))

        _state, thread, started, box = _start_task(
            self, server, "it-task-10", "it-tab-10", "ask_user_question", ask_after_stop,
        )
        self.assertTrue(started.wait(10))
        server._cmd_interrupt_tool({"tabId": "it-tab-10", "toolName": "ask_user_question"})
        stopped.set()
        thread.join(30)
        self.assertFalse(thread.is_alive())
        self.assertEqual(box["tool_result"], USER_INTERRUPTED_MESSAGE)
        with lock:
            asks = [e["type"] for e in events if e.get("type") in ("askUser", "askUserDone")]
        self.assertEqual(asks, [], "a question was left open on every surface")

    def test_task_stop_still_wins_while_waiting_for_an_answer(self) -> None:
        """The whole-task Stop keeps its KeyboardInterrupt semantics."""
        server = _make_server()
        events, lock = _capture(server)

        def ask() -> str:
            return str(server._ask_user_question("Still there?"))

        _state, thread, started, _box = _start_task(
            self, server, "it-task-7", "it-tab-7", "ask_user_question", ask,
        )
        self.assertTrue(started.wait(10))
        self.assertTrue(_asked(events, lock, "Still there?"))
        stop_task(server, "it-tab-7")
        thread.join(30)
        self.assertFalse(thread.is_alive())
        with lock:
            types = [e.get("type") for e in events]
        self.assertIn("task_stopped", types)
        self.assertNotIn("askUserDone", types)


def _ask_after_stops_at_the_queue_lock(test: unittest.TestCase) -> str:
    """Stop two questions as their answer queue's lock is taken; return the third's answer.

    The task thread takes that lock twice per question: to drop stale
    answers (``block`` false) and in each slice of the wait for the
    answer (``block`` true).  Run by :data:`_STRANDED_QUEUE_CHILD`.
    """
    server = _make_server()

    def ask_stopped_at(block: bool) -> None:
        def stop_as_the_lock_is_taken(frame: FrameType, event: str, arg: Any) -> None:
            caller = frame.f_back
            if (
                event == "c_return"
                and frame.f_code is threading.Condition.__enter__.__code__
                and caller is not None
                and caller.f_code is queue.Queue.get.__code__
                and caller.f_locals["block"] is block
            ):
                sys.setprofile(None)
                tool_interrupt.inject_async_exception(
                    threading.get_ident(), ToolCallInterrupted,
                )

        sys.setprofile(stop_as_the_lock_is_taken)
        try:
            server._ask_user_question("Stopped?")
        except ToolCallInterrupted:
            pass
        finally:
            sys.setprofile(None)

    def ask_three_times() -> str:
        ask_stopped_at(block=False)
        ask_stopped_at(block=True)
        return _run_tool("ask_user_question", lambda: server._ask_user_question("Last?"))

    state, thread, _started, box = _start_task(
        test, server, "it-task-11", "it-tab-11", "ask_user_question", ask_three_times,
    )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and state.pending_ask_question != "Last?":
        time.sleep(0.01)
    test.assertEqual(state.pending_ask_question, "Last?", "the task never asked again")
    server._cmd_user_answer({"tabId": "it-tab-11", "answer": "blue"})
    thread.join(30)
    return str(box["tool_result"])


_STRANDED_QUEUE_CHILD = """
import unittest
from kiss.tests.server.test_interrupt_tool_command import _ask_after_stops_at_the_queue_lock
case = unittest.TestCase()
try:
    print(_ask_after_stops_at_the_queue_lock(case), flush=True)
finally:
    case.doCleanups()
"""


class TestInterruptRoundTripOnARealDaemon(LocalDaemonTestCase):
    """A tool-call panel's Stop reaches a real agent's running tool, and the model goes on."""

    def setUp(self) -> None:
        # Created before the daemon, so their cleanups run after its task
        # threads were joined.
        self.model_requests: list[dict[str, Any]] = []
        offline = OfflineFastModel().__enter__()
        self.addCleanup(offline.__exit__, None, None, None)
        self.model = StandInModelServer(self._answer)
        self.addCleanup(self.model.stop)
        super().setUp()
        self.start_daemon()

    def _answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Stand-in model: run a long ``sleep``, then finish once its result is in."""
        self.model_requests.append(request)
        if len(self.model_requests) == 1:
            return tool_call_response("Bash", {"command": "sleep 120", "description": "wait"})
        return finish_response("after the interrupt")

    def test_interrupt_by_call_id_returns_the_message_to_the_model(self) -> None:
        tab_id = f"it-daemon-{uuid.uuid4().hex}"
        ws = local_endpoint.connect(Path(self.endpoint_file), open_timeout=60)
        self.addCleanup(ws.close)
        ws.send(json.dumps({
            "type": "run", "prompt": "sleep for a while", "tabId": tab_id,
            "taskId": uuid.uuid4().hex, "workDir": self.repo, "model": STANDIN_MODEL,
            "modelConfig": self.model.model_config, "useWebTools": False,
            "classifyTasks": False,
        }))
        started_at = time.monotonic()
        call_id: Any = None
        accepted = False
        while True:
            event = json.loads(ws.recv(timeout=60))
            if event.get("tabId") != tab_id:
                continue
            kind = event.get("type")
            if kind == "tool_call" and call_id is None:
                call_id = event["callId"]
            elif kind == "tool_interrupt_ack":
                accepted = accepted or bool(event["accepted"])
            elif kind == "status" and not event.get("running") and call_id is not None:
                break
            if call_id is not None and not accepted:
                # Sent again until accepted: the ``tool_call`` event goes out
                # just before the call registers its interrupt token.
                if kind == "tool_interrupt_ack":
                    time.sleep(0.05)
                ws.send(json.dumps({
                    "type": "interruptTool", "tabId": tab_id, "toolName": "Bash",
                    "callId": call_id,
                }))
        self.assertTrue(accepted, "no interrupt was accepted")
        self.assertLess(time.monotonic() - started_at, 100, "the sleep ran to its end")
        self.assertEqual(len(self.model_requests), 2)
        self.assertIn(USER_INTERRUPTED_MESSAGE, request_text(self.model_requests[1]))


class TestInterruptedToolResultEvent(unittest.TestCase):
    """``JsonPrinter`` stamps call ids and flags interrupted results."""

    def test_tool_call_event_carries_the_call_id(self) -> None:
        server = _make_server()
        events, lock = _capture(server)
        printer = server.printer
        printer._thread_local.task_id = "it-printer-0"
        printer.print("Read", type="tool_call", tool_input={"file_path": "/x"}, call_id=41)
        printer.print("Read", type="tool_call", tool_input={"file_path": "/x"})
        printer.print("Read", type="tool_call", tool_input={"file_path": "/x"}, call_id="7")
        printer.print("Read", type="tool_call", tool_input={"file_path": "/x"}, call_id=True)
        printer._thread_local.task_id = ""
        with lock:
            calls = [e for e in events if e.get("type") == "tool_call"]
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[0]["callId"], 41)
        for event in calls[1:]:
            self.assertNotIn("callId", event)

    def test_streamed_bash_result_keeps_content_when_interrupted(self) -> None:
        server = _make_server()
        events, lock = _capture(server)
        printer = server.printer
        printer._thread_local.task_id = "it-printer-1"
        printer.print("Bash", type="tool_call", tool_input={"command": "sleep 30"})
        printer.print("partial\n", type="system_output")
        printer.print(
            USER_INTERRUPTED_MESSAGE,
            type="tool_result",
            tool_name="Bash",
            tool_input={"command": "sleep 30"},
            is_error=False,
            interrupted=True,
        )
        with lock:
            results = [e for e in events if e.get("type") == "tool_result"]
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["interrupted"])
        self.assertEqual(results[0]["content"], USER_INTERRUPTED_MESSAGE)
        # An ordinary streamed Bash result is still blanked and unflagged.
        printer.print("Bash", type="tool_call", tool_input={"command": "echo x"})
        printer.print("x\n", type="system_output")
        printer.print(
            "exit 0\nx\n", type="tool_result", tool_name="Bash",
            tool_input={"command": "echo x"}, is_error=False,
        )
        with lock:
            results = [e for e in events if e.get("type") == "tool_result"]
        self.assertEqual(len(results), 2)
        self.assertNotIn("interrupted", results[1])
        printer._thread_local.task_id = ""


class TestInjectKeyboardInterruptStillWorks(unittest.TestCase):
    """The whole-task injector now shares the tool interrupt's primitive."""

    def test_inject_keyboard_interrupt_delegates(self) -> None:
        from kiss.server.task_runner import inject_keyboard_interrupt

        caught: list[BaseException] = []
        ready = threading.Event()

        def spin(deadline: float) -> None:
            ready.set()  # inside the try below: an injection from here on is caught
            while time.monotonic() < deadline:
                pass

        def target() -> None:
            try:
                # The busy loop lives in its own function: on CPython
                # 3.13 an async exception delivered at the back-edge of a
                # ``while`` loop written directly inside the ``try`` can
                # bypass the enclosing ``except`` (eval-breaker bug,
                # python/cpython#139622; reproduced on Linux 3.13.12 and
                # Windows 3.13.15, never on 3.14).
                spin(time.monotonic() + 10)
            except KeyboardInterrupt as exc:
                caught.append(exc)

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        self.assertTrue(ready.wait(5))
        assert thread.ident is not None
        self.assertEqual(inject_keyboard_interrupt(thread.ident), 1)
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(caught), 1)
        # No thread has ident 0 (a joined thread's ident may name a new one).
        self.assertEqual(tool_interrupt.inject_async_exception(0, KeyboardInterrupt), 0)
