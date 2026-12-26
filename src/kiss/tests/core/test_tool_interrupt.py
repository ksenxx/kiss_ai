# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for interrupting ONE tool call (the tool panel's Stop).

``kiss.core.tool_interrupt`` lets the daemon interrupt the tool call an
agent thread is running without stopping the task: the tool returns
``"User interrupted the tool call."`` and the agent loop continues.

The agent-level tests drive a real ``KISSAgent.run()`` against a real
local HTTP server speaking the OpenAI chat-completions protocol (no
mocks, no paid calls): the first turn asks for a slow tool, the second
turn — which only happens because the interrupted tool RETURNED — hands
the tool's result to ``finish``.  The Bash test kills a real ``sleep``.
"""

from __future__ import annotations

import functools
import json
import queue
import random
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import pytest

from kiss.agents.sorcar.useful_tools import BackgroundJob, UsefulTools
from kiss.core import stop_signal, tool_interrupt, utils
from kiss.core.base import collecting_trajectories
from kiss.core.kiss_agent import KISSAgent
from kiss.core.tool_interrupt import (
    USER_INTERRUPTED_MESSAGE,
    ToolCallInterrupted,
    end_tool_call,
    interrupt_tool_call,
    new_tool_call,
    register_tool_call,
    result_interruptible,
    unregister_tool_call,
    wait_interruptible,
)
from kiss.tests.core.models.openai_sse_harness import Reply, ScriptedOpenAIServer, serve_loopback
from kiss.tests.frame_watch import back_off_deadline
from kiss.tests.lock_injection import stop_as_it_takes_its_lock

_MODEL = "gpt-4o-mini"
_SLOW_SECONDS = 30.0


def running_tool_name(thread_ident: int) -> str | None:
    """Name of the tool thread *thread_ident* is inside, or ``None``."""
    token = tool_interrupt._RUNNING.get(thread_ident)
    return token.name if token is not None else None


def slow_wait(seconds: float) -> str:
    """Spin in Python for *seconds* (a tool that never blocks in C).

    Args:
        seconds: How long to spin.

    Returns:
        A completion marker.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        pass
    return "slow_wait completed"


def swallowing_wait(seconds: float) -> str:
    """Spin like :func:`slow_wait` but swallow EVERY exception.

    A badly behaved tool: it catches ``BaseException`` and returns
    normally, so the injected interrupt never reaches the agent by
    itself.

    Args:
        seconds: How long to spin.

    Returns:
        What happened.
    """
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline:
            pass
    except BaseException:  # noqa: BLE001 — deliberately misbehaving
        return "swallowed the interrupt"
    return "swallowing_wait completed"


def _chat_completion(tool_call: dict[str, object]) -> bytes:
    return json.dumps({
        "id": "chatcmpl-interrupt",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "", "tool_calls": [tool_call]},
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }).encode()


class _ScriptedModelHandler(BaseHTTPRequestHandler):
    """First turn: call the slow tool; then: finish with the last tool result.

    The class attribute ``first_call`` names the tool the first turn
    asks for (set per test); every later turn reads the previous tool
    result back out of the request's ``tool`` message and calls
    ``finish`` with it, so the agent's final result IS what the tool
    returned to the model.
    """

    first_call: dict[str, object] = {}
    requests: list[dict[str, object]] = []
    handlers: list[threading.Thread] = []
    base_url = ""

    def log_message(self, format: str, *args: object) -> None:
        """Silence the default stderr access log."""

    def do_POST(self) -> None:  # noqa: N802
        """Answer a chat-completions request per the script above."""
        type(self).handlers.append(threading.current_thread())
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        if len(raw) < length:
            # The connection ended mid-body (the endpoint shut it down): no request.
            self.close_connection = True
            return
        body = json.loads(raw) if length else {}
        type(self).requests.append(body)
        messages = body.get("messages", [])
        tool_results = [m for m in messages if m.get("role") == "tool"]
        if not tool_results:
            tool_call: dict[str, object] = {
                "id": "call_1",
                "type": "function",
                "function": dict(type(self).first_call),
            }
        else:
            last = str(tool_results[-1].get("content", ""))
            tool_call = {
                "id": "call_finish",
                "type": "function",
                "function": {
                    "name": "finish",
                    "arguments": json.dumps({"result": last}),
                },
            }
        payload = _chat_completion(tool_call)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _scripted_endpoint() -> Iterator[type[_ScriptedModelHandler]]:
    """Run the scripted local model endpoint; yields its handler class, with its URL.

    The class is this server's own, and on the way out every request
    handler is retired and joined (``serve_loopback``): not even a
    request still being read can read the script or land in the history.
    """
    handler = cast(
        "type[_ScriptedModelHandler]",
        type(
            "_Handler", (_ScriptedModelHandler,),
            {"first_call": {}, "requests": [], "handlers": []},
        ),
    )
    with serve_loopback(handler) as base_url:
        handler.base_url = base_url
        yield handler


@pytest.fixture
def scripted_model() -> Iterator[type[_ScriptedModelHandler]]:
    """The scripted local model endpoint of one test (:func:`_scripted_endpoint`)."""
    with _scripted_endpoint() as handler:
        yield handler


def _fail_cleanup(failure: BaseException | None, message: str) -> None:
    """Fail the test with *message*, as a note on *failure* when the test already failed."""
    if failure is None:
        raise AssertionError(message)
    failure.add_note(message)


def _run_agent(
    base_url: str, tool: Callable[..., Any], name: str, stop: threading.Event,
    outcome: dict[str, object],
) -> None:
    """Thread body: ``KISSAgent.run`` under *stop*, its result or error in *outcome*."""
    stop_signal.set_thread_stop_event(stop)
    agent = KISSAgent(name)
    try:
        outcome["result"] = agent.run(
            _MODEL,
            "Run the tool.",
            tools=[tool],
            max_steps=6,
            model_config={"base_url": base_url, "api_key": "local"},
            verbose=False,
        )
    except BaseException as exc:  # noqa: BLE001 — the test reports it
        outcome["error"] = exc
    outcome["agent"] = agent


@contextmanager
def _agent_in_thread(
    base_url: str, tool: Callable[..., Any], name: str,
) -> Iterator[tuple[threading.Thread, dict[str, object]]]:
    """Run ``KISSAgent.run`` on its own thread; yields the thread and its outcome box.

    Entered inside the endpoint's context: on the way out an unfinished
    run is stopped, the tool call it is in interrupted, and the thread
    joined, so a test that failed midway leaves no agent behind.
    """
    outcome: dict[str, object] = {}
    stop = threading.Event()
    thread = threading.Thread(
        target=_run_agent, args=(base_url, tool, name, stop, outcome), daemon=True,
    )
    thread.start()
    failure: BaseException | None = None
    try:
        yield thread, outcome
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if thread.is_alive():
            stop.set()
            # This thread only: once it ended, its ident may be another's.
            interrupt_tool_call(cast(int, thread.ident), thread=thread)
            thread.join(30)
        if thread.is_alive():
            _fail_cleanup(failure, "the agent did not end once stopped")
        elif "error" in outcome:
            _fail_cleanup(failure, f"agent failed: {outcome['error']!r}")


def _first_line(text: object) -> str:
    """The tool's own text: the model layer appends a usage-info footer."""
    return str(text).splitlines()[0] if str(text).strip() else ""


def _wait_for_tool(thread: threading.Thread, tool_name: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ident = thread.ident
        if ident is not None and running_tool_name(ident) == tool_name:
            return
        time.sleep(0.02)
    raise AssertionError(f"{tool_name} never started running")


def _started_job(tools: UsefulTools, thread: threading.Thread) -> BackgroundJob:
    """The job *thread*'s Bash call runs on *tools*, once its shell has printed ``started``.

    A Stop sent before that could end the call before any shell ran, and
    pass for the kill of a running one.
    """
    deadline = time.monotonic() + 60
    while True:
        jobs = list(tools._jobs.values())
        if jobs and jobs[0].log_path.is_file():
            if "started" in jobs[0].log_path.read_text(errors="replace"):
                return jobs[0]
        assert thread.is_alive() and time.monotonic() < deadline, "the shell never started"
        time.sleep(0.02)


def _join_watchdogs(token: tool_interrupt.ToolCallToken | None = None) -> None:
    """Wait for the watchdog of *token*'s Stop, or of every Stop, to finish."""
    name = "tool-interrupt-" if token is None else f"tool-interrupt-{token.call_id}"
    deadline = time.monotonic() + tool_interrupt._INJECT_AFTER_SECONDS + 20
    for thread in threading.enumerate():
        if thread.name == name or (token is None and thread.name.startswith(name)):
            thread.join(max(0.0, deadline - time.monotonic()))
            assert not thread.is_alive(), f"{thread.name} never finished"


def _stop_in_third_back_off(
    ident: int,
    server: ScriptedOpenAIServer,
    clicks: list[tuple[float, int, bool, bool]],
    over: threading.Event,
) -> None:
    """Thread body: click the Stop of the ``enclosing`` call on *ident* in its third back-off.

    Records when, the requests sent by then, whether the thread was in
    that wait, and whether the Stop was accepted.  A wait not seen in
    30 s still gets the click, so that the run under test ends; none
    comes once *over* is set.
    """
    seen: list[float] = []
    deadline = time.monotonic() + 30
    while len(seen) < 3 and time.monotonic() < deadline:
        if over.is_set():
            return
        found = back_off_deadline(ident, seen)
        if found is None:
            time.sleep(0.01)
        else:
            seen.append(found)
    in_wait = len(seen) == 3 and back_off_deadline(ident, []) == seen[-1]
    sent = len(server.requests)
    clicks.append((time.monotonic(), sent, in_wait, interrupt_tool_call(ident, "enclosing")))


class TestAgentToolInterrupt:
    """The agent loop survives the interrupt and sees the interrupt message."""

    def test_interrupted_python_tool_returns_message_and_task_continues(
        self, scripted_model: type[_ScriptedModelHandler],
    ) -> None:
        scripted_model.first_call = {
            "name": "slow_wait",
            "arguments": json.dumps({"seconds": _SLOW_SECONDS}),
        }
        with _agent_in_thread(scripted_model.base_url, slow_wait, "interrupt-py") as (
            thread, outcome,
        ):
            _wait_for_tool(thread, "slow_wait")
            assert thread.ident is not None
            t0 = time.monotonic()
            # A click on a different tool's panel must not land on this one.
            assert interrupt_tool_call(thread.ident, "Bash") is False
            assert running_tool_name(thread.ident) == "slow_wait"
            assert interrupt_tool_call(thread.ident, "slow_wait") is True
            thread.join(timeout=30)
            assert not thread.is_alive(), "the agent did not finish"
        assert time.monotonic() - t0 < _SLOW_SECONDS / 2, "the tool was not cut short"
        assert "error" not in outcome, f"agent failed: {outcome.get('error')!r}"
        # The model called finish with the tool result it was given.
        assert _first_line(outcome["result"]) == USER_INTERRUPTED_MESSAGE
        # The tool result message the model received.
        tool_msgs = [
            m for req in scripted_model.requests
            for m in cast("list[dict[str, Any]]", req.get("messages", []))
            if m.get("role") == "tool"
        ]
        assert tool_msgs, "the model never received a tool result"
        assert _first_line(tool_msgs[0]["content"]) == USER_INTERRUPTED_MESSAGE
        # Nothing is left registered for the thread once the run ends.
        assert running_tool_name(thread.ident) is None

    def test_uninterrupted_tool_completes_normally(
        self, scripted_model: type[_ScriptedModelHandler],
    ) -> None:
        scripted_model.first_call = {
            "name": "slow_wait",
            "arguments": json.dumps({"seconds": 0.2}),
        }
        with _agent_in_thread(scripted_model.base_url, slow_wait, "no-interrupt") as (
            thread, outcome,
        ):
            thread.join(timeout=30)
        assert "error" not in outcome, f"agent failed: {outcome.get('error')!r}"
        assert _first_line(outcome["result"]) == "slow_wait completed"

    def test_a_request_still_being_read_ends_with_its_endpoint(
        self, capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Half a POST, then the endpoint closes: the rest arriving later is never served.

        The half sent is itself valid JSON, so only the length check keeps
        it out of the history."""
        with _scripted_endpoint() as handler:
            port = urlsplit(handler.base_url).port
            client = socket.create_connection(("127.0.0.1", cast(int, port)), timeout=10)
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 4\r\n\r\n{}")
            deadline = time.monotonic() + 10
            while not handler.handlers:
                assert time.monotonic() < deadline, "the request never reached a handler"
                time.sleep(0.01)
        with client:
            with suppress(OSError):
                client.sendall(b"  ")
            try:
                reply = client.recv(1024)
            except OSError:
                reply = b""
        assert reply == b"" and handler.requests == []
        assert not handler.handlers[0].is_alive()
        assert "Traceback" not in capsys.readouterr().err

    def test_tool_that_swallows_the_interrupt_is_still_interrupted(
        self, scripted_model: type[_ScriptedModelHandler],
    ) -> None:
        """``end_tool_call`` drains an injected interrupt the tool ate."""
        scripted_model.first_call = {
            "name": "swallowing_wait",
            "arguments": json.dumps({"seconds": _SLOW_SECONDS}),
        }
        with _agent_in_thread(
            scripted_model.base_url, swallowing_wait, "interrupt-swallow",
        ) as (thread, outcome):
            _wait_for_tool(thread, "swallowing_wait")
            assert thread.ident is not None
            assert interrupt_tool_call(thread.ident, "swallowing_wait") is True
            thread.join(timeout=30)
            assert not thread.is_alive()
        assert "error" not in outcome, f"agent failed: {outcome.get('error')!r}"
        assert _first_line(outcome["result"]) == USER_INTERRUPTED_MESSAGE

    def test_a_stop_on_the_enclosing_panel_ends_an_inline_helper_agent(
        self, scripted_model: type[_ScriptedModelHandler]
    ) -> None:
        """A tool runs a helper ``KISSAgent.run`` on its own thread (the merge-conflict
        resolver under ``commit_and_merge``).  A Stop accepted on the tool's panel
        reaches the helper's running tool; it must end the helper too — no further
        model request, no result — and the enclosing call ends as interrupted."""
        scripted_model.first_call = {"name": "nested_wait", "arguments": "{}"}
        accepted: list[bool] = []
        helper = KISSAgent("inline helper")

        def nested_wait() -> str:
            """Click the enclosing panel's Stop, then wait as a blocking tool does."""
            call = tool_interrupt.current_tool_call()
            assert call is not None and call.parent is not None
            enclosing = call.parent
            accepted.append(
                interrupt_tool_call(enclosing.thread_ident, enclosing.name, enclosing.call_id)
            )
            # Interrupted at the first slice; the bound only keeps a failure finite.
            tool_interrupt.wait_interruptible(threading.Event(), 5.0)
            return "nested_wait completed"

        def enclosing() -> str:
            """Run the helper inline, as commit_and_merge's conflict resolver does."""
            helper.run(
                _MODEL,
                "Run the tool.",
                tools=[nested_wait],
                max_steps=4,
                model_config={"base_url": scripted_model.base_url, "api_key": "local"},
                verbose=False,
            )
            return "enclosing completed"

        with collecting_trajectories(save=False):
            agent = KISSAgent("enclosing agent")
            agent.function_map = {"enclosing": enclosing}
            _, result, blocked = agent._guarded_execute_tool(
                {"name": "enclosing", "arguments": {}}
            )
        assert accepted == [True] and blocked is None
        assert result == USER_INTERRUPTED_MESSAGE, "the accepted Stop must end the enclosing call"
        assert len(scripted_model.requests) == 1, "a model request after the Stop"
        # The helper's interrupted call is still in its trajectory.
        assert ("user", f"[nested_wait]: {USER_INTERRUPTED_MESSAGE}") in [
            (m["role"], m["content"]) for m in helper.messages
        ]
        assert running_tool_name(threading.get_ident()) is None

    def test_a_stop_on_the_enclosing_panel_ends_an_inline_agents_wait_for_its_provider(
        self,
    ) -> None:
        """Every request of the helper is refused for the key's in-flight requests
        (OpenRouter's 402), so its loop waits 1 s, 2 s, then 4 s before asking again.
        A Stop accepted on the enclosing panel during the 4 s wait ends that wait and
        the call at once, with no further request."""
        refused = Reply(
            status=402,
            json_body={
                "error": {
                    "message": "Retry after in-flight requests settle, or add credits.",
                    "code": 402,
                    "metadata": {"reason": "in_flight_budget_exhausted"},
                }
            },
        )
        helper = KISSAgent("inline helper")

        def enclosing() -> str:
            """Run the helper inline, as commit_and_merge's conflict resolver does."""
            helper.run(
                _MODEL,
                "Run the tool.",
                max_steps=4,
                model_config={"base_url": server.base_url, "api_key": "local"},
                verbose=False,
            )
            return "enclosing completed"

        clicks: list[tuple[float, int, bool, bool]] = []
        over = threading.Event()
        with ScriptedOpenAIServer(lambda request: refused) as server:
            clicker = threading.Thread(
                target=_stop_in_third_back_off,
                args=(threading.get_ident(), server, clicks, over),
                daemon=True,
            )
            clicker.start()
            try:
                with collecting_trajectories(save=False):
                    agent = KISSAgent("enclosing agent")
                    agent.function_map = {"enclosing": enclosing}
                    _, result, _ = agent._guarded_execute_tool(
                        {"name": "enclosing", "arguments": {}}
                    )
                ended = time.monotonic()
            finally:
                over.set()
                clicker.join(5)
            assert not clicker.is_alive()
            assert clicks, "the call ended before its third wait"
            clicked, sent_by_then, in_wait, accepted = clicks[0]
            assert in_wait, "the third wait was never seen"
            assert accepted
            assert len(server.requests) == sent_by_then, "a model request after the Stop"
        assert result == USER_INTERRUPTED_MESSAGE
        assert ended - clicked < 2.0, "the Stop did not end the helper's wait"

    def test_interrupted_bash_kills_the_process_promptly(
        self, scripted_model: type[_ScriptedModelHandler],
    ) -> None:
        scripted_model.first_call = {
            "name": "Bash",
            "arguments": json.dumps({
                "command": f"echo started; sleep {int(_SLOW_SECONDS)}; echo finished",
                "description": "sleep",
            }),
        }
        tools = UsefulTools()
        with _agent_in_thread(scripted_model.base_url, tools.Bash, "interrupt-bash") as (
            thread, outcome,
        ):
            _wait_for_tool(thread, "Bash")
            assert thread.ident is not None
            job = _started_job(tools, thread)
            t0 = time.monotonic()
            assert interrupt_tool_call(thread.ident, "Bash") is True
            thread.join(timeout=30)
            assert not thread.is_alive(), "the agent did not finish"
        assert time.monotonic() - t0 < 10, "the sleeping shell was not killed promptly"
        job.ended.result(timeout=10)
        assert job.returncode() is not None
        assert "error" not in outcome, f"agent failed: {outcome.get('error')!r}"
        assert _first_line(outcome["result"]) == USER_INTERRUPTED_MESSAGE


class _ReturningTool(threading.Thread):
    """A tool call that returns when released, then runs "the agent loop" (a wait)."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.token: tool_interrupt.ToolCallToken | None = None
        self.registered = threading.Event()
        self.release = threading.Event()
        self.ended = threading.Event()
        self.after = threading.Event()
        self.outcome = "never ran"

    def run(self) -> None:
        token = new_tool_call("paused injector")
        register_tool_call(token)
        try:
            self.token = token
            self.registered.set()
            self.release.wait(30)
            end_tool_call(token)
            self.ended.set()
            self.after.wait(30)
            self.outcome = "clean"
        except ToolCallInterrupted:
            self.outcome = "late" if self.ended.is_set() else "in end_tool_call"
        finally:
            unregister_tool_call(token)


class _PauseBeforeInjecting:
    """A profile hook for the injector's thread: pause on the call of
    ``inject_async_exception``, i.e. after the ``closing`` check, before the injection."""

    def __init__(self) -> None:
        self.paused = threading.Event()
        self.resume = threading.Event()

    def __call__(self, frame: Any, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is tool_interrupt.inject_async_exception.__code__:
            self.paused.set()
            assert self.resume.wait(30), "the test never resumed the injector"


class _Injector(threading.Thread):
    """Force the injection on a thread of its own, under the pausing hook."""

    def __init__(self, token: tool_interrupt.ToolCallToken, hook: _PauseBeforeInjecting) -> None:
        super().__init__(daemon=True)
        self.token = token
        self.hook = hook
        self.injected: bool | None = None

    def run(self) -> None:
        sys.setprofile(self.hook)
        try:
            self.injected = tool_interrupt._inject_unless_closing(self.token)
        finally:
            sys.setprofile(None)


def _stop_as_the_watchdog_is_created(frame: Any, event: str, arg: object) -> None:
    """A profile hook for a signalling thread: a task Stop (``KeyboardInterrupt``) landing
    after the call was marked and its event set, before its watchdog starts."""
    if event == "call" and frame.f_code is threading.Thread.__init__.__code__:
        raise KeyboardInterrupt


def _start_under_an_interrupted_call(tokens: list[tool_interrupt.ToolCallToken]) -> None:
    """Start a call under one a Stop was accepted on: it starts interrupted, its event set."""
    outer = new_tool_call("outer")
    register_tool_call(outer)
    try:
        assert interrupt_tool_call(outer.thread_ident) is True
        tokens.append(new_tool_call("nested"))
        try:
            register_tool_call(tokens[0])
        finally:
            unregister_tool_call(tokens[0])
    finally:
        unregister_tool_call(outer)


class TestRegistry:
    """The running-tool registry and its guards."""

    def test_no_tool_call_on_thread_is_rejected(self) -> None:
        assert interrupt_tool_call(threading.get_ident()) is False
        assert running_tool_name(threading.get_ident()) is None
        assert tool_interrupt.current_tool_call() is None
        assert tool_interrupt.current_tool_interrupt_event() is None

    def test_dead_thread_cannot_be_injected(self) -> None:
        published: queue.SimpleQueue[tool_interrupt.ToolCallToken] = queue.SimpleQueue()
        claimed = threading.Event()
        gate = threading.Event()

        def target() -> None:
            token = new_tool_call("ghost")
            register_tool_call(token)
            published.put(token)
            # The test releases the gate however it ends, once it decided on the token.
            gate.wait(60)
            if not claimed.is_set():
                unregister_tool_call(token)  # the test gave up on it: leave no ghost
            # A claimed token is left registered on purpose: the thread dies with it.

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        token: tool_interrupt.ToolCallToken | None = None
        failure: BaseException | None = None
        try:
            token = published.get(timeout=10)
            claimed.set()  # from here on the test unregisters it
            gate.set()
            thread.join(5)
            assert not thread.is_alive()
            # The cooperative signal is accepted (the registry still lists
            # the call) ...
            assert interrupt_tool_call(token.thread_ident, "ghost") is True
            assert token.event.is_set()
            # ... but the forced injection finds no such thread.
            assert tool_interrupt._inject_unless_closing(token) is False
            assert token.injected is False
            # A foreign token must not unregister another thread's call.
            foreign = tool_interrupt.ToolCallToken("ghost")
            foreign.thread_ident = token.thread_ident
            tool_interrupt.unregister_tool_call(foreign)
            assert running_tool_name(token.thread_ident) == "ghost"
            tool_interrupt.unregister_tool_call(token)
            assert running_tool_name(token.thread_ident) is None
            assert interrupt_tool_call(token.thread_ident, "ghost") is False
        except BaseException as exc:
            failure = exc
            raise
        finally:
            # Clean the registry for later tests, however the test ended.
            gate.set()
            thread.join(5)
            if token is not None:
                tool_interrupt.unregister_tool_call(token)
            if thread.is_alive():
                _fail_cleanup(failure, "the ghost's thread did not end")

    def test_call_id_must_match_when_given(self) -> None:
        token = new_tool_call("Read")
        # The first click's watchdog decides under this lock: held until the call
        # is closed, it cannot inject into this thread however late it runs.
        with tool_interrupt._INJECT_LOCK:
            register_tool_call(token)
            try:
                assert token.call_id > 0
                assert interrupt_tool_call(token.thread_ident, "Read", token.call_id + 1) is False
                assert not token.interrupted
                assert interrupt_tool_call(token.thread_ident, "Read", token.call_id) is True
                assert token.interrupted
                # A second click while the first is in flight is absorbed.
                assert interrupt_tool_call(token.thread_ident, "Read", token.call_id) is True
            finally:
                unregister_tool_call(token)
        # A closing call is no longer a target.
        assert interrupt_tool_call(token.thread_ident) is False
        # Its watchdog finds it closed and never injects.
        _join_watchdogs(token)
        assert token.injected is False
        assert tool_interrupt._inject_unless_closing(token) is False

    def test_raise_if_interrupted_is_cooperative(self) -> None:
        tool_interrupt.raise_if_interrupted()  # no tool call: no-op
        token = new_tool_call("Wait")
        with tool_interrupt._INJECT_LOCK:  # the watchdog cannot inject before the close
            register_tool_call(token)
            try:
                tool_interrupt.raise_if_interrupted()  # not interrupted: no-op
                assert interrupt_tool_call(token.thread_ident, "Wait") is True
                with pytest.raises(ToolCallInterrupted):
                    tool_interrupt.raise_if_interrupted()
                assert token.closing is True
                assert tool_interrupt.current_tool_call() is None
            finally:
                unregister_tool_call(token)
        _join_watchdogs(token)
        assert token.injected is False, "a call that raised itself is never injected"

    def test_event_and_current_call_follow_the_thread(self) -> None:
        token = new_tool_call("probe")
        register_tool_call(token)
        try:
            assert tool_interrupt.current_tool_call() is token
            assert tool_interrupt.current_tool_interrupt_event() is token.event
            assert not token.event.is_set()
            assert running_tool_name(threading.get_ident()) == "probe"
        finally:
            end_tool_call(token)
        assert tool_interrupt.current_tool_call() is None
        # Idempotent on a token that is already gone.
        unregister_tool_call(token)
        end_tool_call(token)

    def test_end_tool_call_drains_an_injection_that_raced_the_return(self) -> None:
        token = new_tool_call("drainer")
        register_tool_call(token)
        main_ident = threading.get_ident()
        gate = threading.Event()
        try:
            try:
                # Force the injection directly, as the watchdog would
                # after the grace period, while this thread is inside a
                # C-level wait where it cannot land.
                def inject_now() -> None:
                    interrupt_tool_call(main_ident, "drainer")
                    tool_interrupt._inject_unless_closing(token)
                    gate.set()

                injector = threading.Thread(target=inject_now, daemon=True)
                injector.start()
                gate.wait(5)
                # Whether the interrupt already landed or is still
                # pending, it must surface here and nowhere later.
                end_tool_call(token)
            except ToolCallInterrupted:
                pass
            else:
                raise AssertionError("the interrupt never surfaced")
        finally:
            unregister_tool_call(token)
        assert token.interrupted is True
        assert token.injected is True
        assert token.event.is_set()
        assert running_tool_name(main_ident) is None

    def test_a_return_waits_out_an_injector_paused_inside_its_verdict(self) -> None:
        """The injector has passed its ``closing`` check and is about to inject when
        it is descheduled for longer than the drain deadline.  The tool's return
        must wait for the verdict, however long: the interrupt lands inside
        ``end_tool_call``, never in whatever the thread runs next."""
        tool = _ReturningTool()
        tool.start()
        hook = _PauseBeforeInjecting()
        injector: _Injector | None = None
        try:
            assert tool.registered.wait(5)
            token = tool.token
            assert token is not None
            # Only this injector, no Stop: a Stop's own watchdog could inject first.
            injector = _Injector(token, hook)
            injector.start()
            assert hook.paused.wait(5), "the injector never reached the injection"
            tool.release.set()  # the tool returns while the injector is paused
            deadline = time.monotonic() + 5
            while not token.closing:  # end_tool_call has begun: it waits for the verdict
                assert time.monotonic() < deadline, "the tool never began closing"
                time.sleep(0.005)
            assert not tool.ended.wait(tool_interrupt._DRAIN_SECONDS + 0.5), (
                "the tool returned with an injection pending"
            )
        finally:
            hook.resume.set()
            tool.release.set()
            tool.after.set()
            tool.join(5)
            if injector is not None:
                injector.join(5)
        assert injector is not None
        assert not injector.is_alive() and not tool.is_alive()
        assert injector.injected is True and token.injected is True
        assert tool.outcome == "in end_tool_call"
        assert running_tool_name(token.thread_ident) is None

    def test_cooperative_signal_alone_leaves_a_returned_result_alone(self) -> None:
        """A tool that returned on its own before the grace period keeps its result."""
        token = new_tool_call("quick")
        with tool_interrupt._INJECT_LOCK:  # the watchdog cannot inject before the close
            register_tool_call(token)
            try:
                assert interrupt_tool_call(token.thread_ident, "quick") is True
                end_tool_call(token)  # no injection yet: nothing to raise
            finally:
                unregister_tool_call(token)
        assert token.closing is True
        _join_watchdogs(token)
        assert token.injected is False

    def test_return_racing_an_injection_never_leaks_the_exception(self) -> None:
        """Thousands of Stop clicks racing tool returns: none escapes, no lock sticks."""
        outcome = {"calls": 0, "interrupted": 0, "escaped": 0}
        errors: list[BaseException] = []
        stop = threading.Event()
        saved_grace = tool_interrupt._INJECT_AFTER_SECONDS
        tool_interrupt._INJECT_AFTER_SECONDS = 0.0  # inject at once
        try:

            def worker() -> None:
                try:
                    race()
                except BaseException as exc:  # noqa: BLE001 — the controller reports it
                    errors.append(exc)

            def race() -> None:
                while not stop.is_set():
                    token = tool_interrupt.new_tool_call("racer")
                    try:
                        try:
                            tool_interrupt.register_tool_call(token)
                            # The call blocks like a real tool (I/O,
                            # sleep) for a random 0-2 ms.  A busy spin
                            # instead never let the watchdog thread take
                            # the GIL on Windows before the call closed
                            # (0 injections in 350k calls), so the race
                            # was never exercised there; with a blocking
                            # body both outcomes -- injected, and
                            # returned first -- occur on every platform
                            # (measured: hundreds of each per run).
                            time.sleep(random.uniform(0, 0.002))
                            end_tool_call(token)
                        except ToolCallInterrupted:
                            outcome["interrupted"] += 1
                        finally:
                            unregister_tool_call(token)
                        outcome["calls"] += 1
                    except ToolCallInterrupted:
                        outcome["escaped"] += 1

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 3.0
                clicks = 0
                while time.monotonic() < deadline:
                    assert thread.is_alive(), (outcome, errors)
                    interrupt_tool_call(cast(int, thread.ident), "racer")
                    clicks += 1
                    # Paced like a human: a tight loop would keep the GIL
                    # from the tool thread and turn the race into a stall.
                    time.sleep(0.001)
            finally:
                stop.set()
                thread.join(10)
        finally:
            tool_interrupt._INJECT_AFTER_SECONDS = saved_grace
        assert not thread.is_alive(), "the worker wedged"
        assert errors == [] and outcome["escaped"] == 0, (outcome, errors)
        assert outcome["interrupted"] > 0, outcome
        assert clicks > 0
        # Every watchdog thread has exited and the injector lock is free.
        _join_watchdogs()
        assert tool_interrupt._INJECT_LOCK.acquire(timeout=1)
        tool_interrupt._INJECT_LOCK.release()

    @pytest.mark.parametrize(
        "cut",
        [
            _stop_as_the_watchdog_is_created,
            stop_as_it_takes_its_lock(threading.Event.set, tool_interrupt._signal),
        ],
        ids=["creating-the-watchdog", "setting-the-event"],
    )
    def test_a_stop_cut_short_before_its_watchdog_is_completed_by_the_next(self, cut: Any) -> None:
        """A Stop whose sender was itself stopped between the mark and the watchdog's start
        left the call marked with nothing to force it; every later Stop returned at the mark.
        One stopped where the bare ``event.set()`` had taken the event's lock left that lock
        held: the next Stop blocked on it for good, holding ``_INJECT_LOCK``."""
        tokens: list[tool_interrupt.ToolCallToken] = []
        outcomes: list[str] = []
        over: list[bool] = []  # no Event: the injected thread must hold no lock

        def deaf_tool() -> None:
            token = new_tool_call("deaf")
            tokens.append(token)
            try:
                register_tool_call(token)
                for _ in range(6000):  # never looks at its own event
                    if over:
                        break
                    time.sleep(0.005)
                end_tool_call(token)
            except ToolCallInterrupted:
                outcomes.append("interrupted")
            finally:
                unregister_tool_call(token)

        def cut_short_stop() -> None:
            sys.setprofile(cut)
            try:
                interrupt_tool_call(tokens[0].thread_ident)
            except KeyboardInterrupt:
                outcomes.append("sender stopped")
            finally:
                sys.setprofile(None)

        worker = threading.Thread(target=deaf_tool, daemon=True)
        worker.start()
        try:
            _wait_for_tool(worker, "deaf")
            sender = threading.Thread(target=cut_short_stop)
            sender.start()
            sender.join(10)
            token = tokens[0]
            assert outcomes == ["sender stopped"] and token.interrupted and token.event.is_set()
            assert interrupt_tool_call(token.thread_ident) is True
            worker.join(tool_interrupt._INJECT_AFTER_SECONDS + 10)
            assert outcomes == ["sender stopped", "interrupted"], "the next Stop armed no watchdog"
            assert running_tool_name(token.thread_ident) is None
        finally:
            over.append(True)
            worker.join(10)

    def test_a_stop_landing_as_a_call_starts_interrupted_leaves_its_event_free(self) -> None:
        """A call started under an interrupted one sets its own event, on the tool's thread.
        The task's Stop raised where that bare ``set()`` had taken the event's lock left it
        held: a click on the enclosing panel, which signals the nested call too, blocked on
        it for good, holding ``_INJECT_LOCK``."""
        tokens: list[tool_interrupt.ToolCallToken] = []
        outcome: list[object] = []
        hook = stop_as_it_takes_its_lock(threading.Event.set, register_tool_call)
        start = functools.partial(_start_under_an_interrupted_call, tokens)
        starter = threading.Thread(target=_wait_under, args=(hook, start, outcome), daemon=True)
        starter.start()
        starter.join(10)
        assert outcome == [KeyboardInterrupt]
        click = threading.Thread(target=tokens[0].event.set, daemon=True)
        click.start()
        click.join(5)
        assert not click.is_alive(), "the stopped start left its event's lock held"


class _HeldAsAWaitTakesItsLock:
    """A profile hook for a waiting thread: hold it where the wait's ``Condition.__enter__``
    returns with the lock, ahead of the ``with`` block that would release it (CPython
    gh-74174), until the test has injected the task Stop."""

    def __init__(self) -> None:
        self.at_lock: queue.SimpleQueue[None] = queue.SimpleQueue()
        self.injected: queue.SimpleQueue[None] = queue.SimpleQueue()

    def __call__(self, frame: Any, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is threading.Condition.__enter__.__code__:
            sys.setprofile(None)
            self.at_lock.put(None)
            self.injected.get(timeout=30)


def _wait_under(hook: Any, wait: Callable[[], object], outcome: list[object]) -> None:
    """Thread body: run *wait* under the profile *hook*; record its result or exception class."""
    sys.setprofile(hook)
    try:
        outcome.append(wait())
    except BaseException as exc:
        outcome.append(type(exc))
    finally:
        sys.setprofile(None)


def _publish_when_told(told: queue.SimpleQueue[None], publish: Callable[[], object]) -> None:
    """Thread body of the worker a wait is for: publish once the waiter has ended."""
    told.get(timeout=30)
    publish()


def _outer_step(
    inner_done: queue.SimpleQueue[None], injected: queue.SimpleQueue[None], steps: list[str],
) -> None:
    """A protected step with a protected call inside it, then work a Stop must not cut."""
    tool_interrupt.call_without_injection(steps.append, "inner")
    inner_done.put(None)
    injected.get(timeout=10)
    steps.append("outer")


def _hold_twice(
    inner_done: queue.SimpleQueue[None], injected: queue.SimpleQueue[None], steps: list[str],
) -> None:
    """Thread body: run :func:`_outer_step` with the Stop held back; note the Stop it ends in."""
    try:
        tool_interrupt.call_without_injection(_outer_step, inner_done, injected, steps)
    except KeyboardInterrupt:
        steps.append("stopped")


class TestWaitSlices:
    """``result_interruptible`` and ``wait_interruptible`` under a Stop injected into a slice."""

    @pytest.mark.parametrize("waited_on", ["future", "event"])
    def test_a_stop_landing_as_a_slice_takes_its_lock_strands_no_publisher(
        self, waited_on: str
    ) -> None:
        """``Future.result`` and ``Event.wait`` take a condition.  A Stop raised right after
        that left it held for good, and the worker publishing under it (``set_result``,
        ``set``) never returned.  The Stop is raised once the slice has ended instead."""
        future: Future[str] = Future()
        event = threading.Event()
        wait, publish = {
            "future": (
                functools.partial(result_interruptible, future),
                functools.partial(future.set_result, "hit"),
            ),
            "event": (functools.partial(wait_interruptible, event, 30), event.set),
        }[waited_on]
        hook = _HeldAsAWaitTakesItsLock()
        outcome: list[object] = []
        told: queue.SimpleQueue[None] = queue.SimpleQueue()
        # The worker exists while the waiter runs: a thread started after the waiter
        # ended could get its ident, and with it the future's leaked reentrant lock.
        publisher = threading.Thread(target=_publish_when_told, args=(told, publish), daemon=True)
        publisher.start()
        waiter: threading.Thread | None = None
        try:
            waiter = threading.Thread(target=_wait_under, args=(hook, wait, outcome), daemon=True)
            waiter.start()
            hook.at_lock.get(timeout=10)
            assert tool_interrupt.inject_async_exception(
                cast(int, waiter.ident), KeyboardInterrupt
            )
        finally:
            hook.injected.put(None)
            try:
                if waiter is not None and waiter.ident is not None:
                    waiter.join(10)  # the waiter ends before the publisher may run
            finally:
                told.put(None)
                publisher.join(5)
        assert waiter is not None and not waiter.is_alive(), "the stopped wait never ended"
        assert outcome == [KeyboardInterrupt]
        assert not publisher.is_alive(), "the stopped wait left its lock held under the worker"

    def test_a_stop_after_a_nested_hold_ended_waits_for_the_outer_one(self) -> None:
        """A protected call made inside another joins its hold.  The inner call's end ended
        the hold, and a Stop injected after it cut the rest of the outer step short (the
        spawn of a child inside a step that had taken a lock)."""
        inner_done: queue.SimpleQueue[None] = queue.SimpleQueue()
        injected: queue.SimpleQueue[None] = queue.SimpleQueue()
        steps: list[str] = []
        holder = threading.Thread(
            target=_hold_twice, args=(inner_done, injected, steps), daemon=True,
        )
        holder.start()
        inner_done.get(timeout=10)
        assert tool_interrupt.inject_async_exception(cast(int, holder.ident), KeyboardInterrupt)
        injected.put(None)
        holder.join(10)
        assert steps == ["inner", "outer", "stopped"]


class _LetGoOnceRefused:
    """A profile hook for a tool thread: once removing ``path`` was refused (the retry
    loop checks whether the sharing violation may clear), set ``refused``."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.refused = threading.Event()

    def __call__(self, frame: Any, event: str, arg: object) -> None:
        if (
            event == "call"
            and frame.f_code is utils._sharing_violation_may_clear.__code__
            and frame.f_locals.get("path") == self.path
        ):
            self.refused.set()


def _hold_without_share_delete(
    path: Path, release: threading.Event, held: threading.Event, errors: list[BaseException],
) -> None:
    """Keep *path* open until *release* (30 s at most), as a dying process or a virus
    scanner does on Windows.

    The handle allows reading and writing by others but not deletion, so
    ``DeleteFile`` on *path* fails with a sharing violation meanwhile.
    *held* is set once the handle is open; an error opening or closing
    it lands in *errors*.
    """
    if sys.platform == "win32":
        import _winapi

        try:
            handle = _winapi.CreateFile(
                str(path), _winapi.GENERIC_READ, 1 | 2, 0, _winapi.OPEN_EXISTING, 0, 0,
            )
            try:
                held.set()
                release.wait(30)
            finally:
                _winapi.CloseHandle(handle)
        except BaseException as exc:  # noqa: BLE001 — the test reports it
            errors.append(exc)


class TestBashMonitor:
    """The Bash tool's process-group monitor observes the tool's event."""

    def test_bash_without_a_task_stop_event_is_killed_by_the_interrupt(self) -> None:
        results: dict[str, object] = {}
        tools = UsefulTools()

        def target() -> None:
            token = new_tool_call("Bash")
            register_tool_call(token)
            try:
                try:
                    results["out"] = tools.Bash(
                        "echo started; sleep 30; echo late", description="sleep",
                    )
                    end_tool_call(token)
                except ToolCallInterrupted:
                    results["out"] = USER_INTERRUPTED_MESSAGE
            finally:
                unregister_tool_call(token)

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        try:
            job = _started_job(tools, thread)
            t0 = time.monotonic()
            assert interrupt_tool_call(cast(int, thread.ident), "Bash") is True
            thread.join(15)
        finally:
            if thread.is_alive():  # the test failed before its own Stop
                interrupt_tool_call(cast(int, thread.ident))
                thread.join(15)
        assert not thread.is_alive()
        assert time.monotonic() - t0 < 10
        assert results["out"] == USER_INTERRUPTED_MESSAGE
        job.ended.result(timeout=10)
        assert job.returncode() is not None

    @pytest.mark.skipif(sys.platform != "win32", reason="POSIX unlinks a file others hold open")
    def test_the_interrupt_wins_over_a_holder_of_the_job_log(self) -> None:
        """A job log held open for a moment after the kill is removed once let go.

        On Windows a process of the killed tree, or a virus scanner, can
        hold the log past ``taskkill``; removing it then failed with
        ``PermissionError``, which replaced the interrupt.
        """
        tools = UsefulTools()
        results: dict[str, object] = {}
        hook = _LetGoOnceRefused()
        release = threading.Event()

        def target() -> None:
            token = new_tool_call("Bash")
            register_tool_call(token)
            sys.setprofile(hook)
            try:
                results["out"] = tools.Bash(
                    "echo started; sleep 30; echo late", description="sleep",
                )
            except BaseException as e:
                results["out"] = e
            finally:
                sys.setprofile(None)
                unregister_tool_call(token)

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        held = threading.Event()
        errors: list[BaseException] = []
        holder: threading.Thread | None = None
        try:
            job = _started_job(tools, thread)
            hook.path = job.log_path
            holder = threading.Thread(
                target=_hold_without_share_delete, args=(job.log_path, release, held, errors),
                daemon=True,
            )
            holder.start()
            assert held.wait(10), errors
            assert interrupt_tool_call(cast(int, thread.ident), "Bash", thread=thread) is True
            # The holder lets go once the removal was refused, not on a timer.
            assert hook.refused.wait(15), "the log's removal was never refused"
            release.set()
            thread.join(15)
        finally:
            release.set()
            if thread.is_alive():  # the test failed before its own Stop took effect
                interrupt_tool_call(cast(int, thread.ident), thread=thread)
                thread.join(15)
            if holder is not None:
                holder.join(5)
        assert holder is not None
        assert not thread.is_alive() and not holder.is_alive() and errors == []
        assert isinstance(results["out"], ToolCallInterrupted), results["out"]
        assert not job.log_path.exists()

    def test_bash_with_both_events_still_honours_the_task_stop(self) -> None:
        stop = threading.Event()
        results: dict[str, object] = {}
        tools = UsefulTools(stop_event=stop)

        def target() -> None:
            token = new_tool_call("Bash")
            register_tool_call(token)
            try:
                results["out"] = tools.Bash(  # a word no temp path holds
                    "echo started; sleep 30; echo woke-up-late", description="sleep",
                )
            finally:
                unregister_tool_call(token)

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        try:
            job = _started_job(tools, thread)
        finally:
            stop.set()
            thread.join(15)
        assert not thread.is_alive()
        assert "woke-up-late" not in str(results["out"])
        job.ended.result(timeout=10)
        assert job.returncode() is not None
