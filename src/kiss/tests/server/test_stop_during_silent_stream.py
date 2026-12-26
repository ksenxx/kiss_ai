# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: Stop must land while a model stream is silent.

Bug reproduction (post-mortem ``reports/stop_button_delay_2026-08-05.html``,
task ``709ebce3`` in ``~/.kiss/history.db``, 5 Aug 2026):

* A sub-agent issued an Anthropic request at 04:58:34 that returned
  response headers and then delivered NOTHING for 178 seconds.
* The user pressed Stop repeatedly.  ``AgentServer._signal_stop`` set the
  task's stop event every time, but the flag is only read when the agent
  emits something (``JsonPrinter.print`` / ``token_callback``), and the
  forced ``KeyboardInterrupt`` cannot be delivered to a thread parked in
  a C-level socket read.  The task therefore ignored Stop until the
  stream finally produced its first event, at 05:01:32 — three minutes
  of a button that looked broken.

Fix under test: the requesting thread publishes its stop event via
:mod:`kiss.core.stop_signal` (``JsonPrinter._thread_local.stop_event`` is
a property over it), and ``_StreamStallWatchdog`` watches that event
alongside the stall clock.  A stop now closes the wedged response within
one poll interval, and the aborted call raises ``KeyboardInterrupt`` —
the same signal the cooperative path raises — instead of the retryable
``TimeoutError`` a stall produces, which the agentic loop would answer by
re-asking the model.

Test strategy (no mocks, patches, or fakes): a local
``ThreadingHTTPServer`` speaks the real Anthropic SSE wire format to the
real ``anthropic`` SDK client, routed through the SDK's own
``ANTHROPIC_BASE_URL``, and stalls exactly like the production request
did.  The stop event is bound the way production binds it — by assigning
``JsonPrinter._thread_local.stop_event`` on the thread making the call.
The stall timeout is set far above the test deadline so a passing test
can only be explained by the stop, never by the stall watchdog.
"""

from __future__ import annotations

import functools
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from typing import Any

import pytest

from kiss.core.models.anthropic_model import AnthropicModel
from kiss.server.json_printer import JsonPrinter
from kiss.tests.agents.sorcar.local_model_server import ScriptedHandler, serve
from kiss.tests.persistence_helpers import keep_leftover_worker, retire_when_drained

_MODEL = "claude-stop-under-test"
# Far above the test deadline: the stall watchdog must never be what
# ends these calls.
_STALL_TIMEOUT = 120.0
_DEADLINE = 15.0

_FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Finish the task",
        "parameters": {
            "type": "object",
            "properties": {"result": {"type": "string"}},
            "required": ["result"],
        },
    },
}


def _sse(event_type: str, payload: dict[str, Any]) -> bytes:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n".encode()


def _thinking_prefix(model_name: str) -> list[bytes]:
    """A turn that starts thinking and then goes quiet forever."""
    return [
        _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model_name,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            },
        ),
        _sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "thinking",
                    "thinking": "",
                    "signature": "",
                },
            },
        ),
        _sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "thinking_delta",
                    "thinking": "Let me think…",
                },
            },
        ),
    ]


class _SilentState:
    """The policy and signals of one silent server (one per fixture)."""

    def __init__(self) -> None:
        self.url = ""
        self.mode = "silent"
        #: Releases every handler; set before the server is torn down.
        self.stop = threading.Event()
        #: Set once a handler has sent everything it ever will.
        self.serving = threading.Event()


class _SilentHandler(ScriptedHandler):
    """Answers /v1/messages with headers and then no events at all.

    ``state`` is bound per server by :func:`_serve_silent`.
    """

    state: _SilentState

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else {}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if self.state.mode == "think_then_silent":
            for chunk in _thinking_prefix(body.get("model", _MODEL)):
                self.wfile.write(chunk)
            self.wfile.flush()
        self.state.serving.set()
        self.state.stop.wait(timeout=120.0)


def _serve_silent(handler: type[_SilentHandler]) -> Iterator[_SilentState]:
    """Serve *handler* with a state of its own for one fixture; release and drain it after.

    :func:`local_model_server.serve` bounds every read, closes the
    listener and joins the serving thread and every handler; the
    handlers wait on this server's own ``stop``, set when the test ends.
    That drain waits for every turn a test left running
    (:func:`retire_when_drained`), so a late turn still finds its endpoint.
    """
    state = _SilentState()
    bound = type(handler.__name__, (handler,), {"state": state})
    served = ExitStack()
    state.url, _requests = served.enter_context(serve([], bound))
    try:
        yield state
    finally:
        state.stop.set()
        retire_when_drained(served.close)


@pytest.fixture
def silent_server() -> Iterator[_SilentState]:
    """A local Anthropic endpoint that accepts a request and goes quiet."""
    yield from _serve_silent(_SilentHandler)


def _make_model(
    monkeypatch: pytest.MonkeyPatch,
    server_url: str,
    token_callback: Callable[[str], None] | None = None,
    thinking_callback: Callable[[bool], None] | None = None,
) -> AnthropicModel:
    """Build a model through the real ``initialize()`` code path."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server_url.removesuffix("/v1"))
    model = AnthropicModel(
        _MODEL,
        api_key="test-key",
        model_config={"stream_stall_timeout": _STALL_TIMEOUT},
        token_callback=token_callback,
        thinking_callback=thinking_callback,
    )
    model.initialize("Use one browser profile in web_use_tool.py.")
    return model


class _Thinking:
    """A ``thinking_callback`` that records its calls and signals the first start."""

    def __init__(self) -> None:
        self.calls: list[bool] = []
        #: Set once the client has opened the thinking bracket.
        self.started = threading.Event()

    def __call__(self, on: bool) -> None:
        self.calls.append(on)
        if on:
            self.started.set()


def _run_turn(
    turn: Callable[[], object], stop_event: threading.Event, outcome: dict[str, Any],
) -> None:
    """Run *turn* with *stop_event* bound as ``task_runner`` binds it.

    Records the exception the turn raised under ``"error"`` and the
    monotonic time it unwound at under ``"done"``.
    """
    printer = JsonPrinter()
    printer._thread_local.stop_event = stop_event
    try:
        turn()
    except BaseException as exc:  # noqa: BLE001 — reported to the test
        outcome["error"] = exc
    finally:
        printer._thread_local.stop_event = None
        outcome["done"] = time.monotonic()


def _call_with_stop(
    turn: Callable[[], object], ready: threading.Event, server: _SilentState,
) -> tuple[BaseException | None, float]:
    """Run one model *turn* and press Stop once it is parked on the silent stream.

    The turn runs on a worker thread with its own stop event bound (by
    assigning ``JsonPrinter._thread_local.stop_event``, as
    ``task_runner`` does).  This thread waits for *ready* (the server
    sent all it will, or the client opened its thinking bracket), sets
    the stop event and gives the worker :data:`_DEADLINE` seconds to
    unwind.  Whatever happens, the stop is set and *server* releases its
    handlers before the worker is joined, so no turn outlives the test.

    Returns:
        The exception the turn raised (``None`` when it returned) and the
        seconds from the Stop to the moment the worker unwound.
    """
    stop_event = threading.Event()
    outcome: dict[str, Any] = {}
    worker = threading.Thread(target=_run_turn, args=(turn, stop_event, outcome), daemon=True)
    worker.start()
    try:
        assert ready.wait(_DEADLINE), f"the turn did not reach the silent stream in {_DEADLINE}s"
        pressed = time.monotonic()
        stop_event.set()
        worker.join(_DEADLINE)
        if worker.is_alive():
            pytest.fail(
                f"model call still running {_DEADLINE}s after Stop — the stop "
                f"event is not reaching the stream (pre-fix behaviour)"
            )
    finally:
        stop_event.set()
        server.stop.set()
        worker.join(_DEADLINE)
        if worker.is_alive():  # its server stays open, the next test waits for it
            keep_leftover_worker(worker)
        # Checked even when an assertion above fired (it stays chained), so
        # no turn is left running into the fixture's teardown unreported.
        assert not worker.is_alive(), f"the turn still runs {_DEADLINE}s after its cleanup"
    return outcome.get("error"), outcome["done"] - pressed


def _anthropic_turn(model: AnthropicModel) -> Callable[[], object]:
    """Return the tool-calling turn Sorcar's agentic loop makes on *model*."""
    return functools.partial(
        model.generate_and_process_with_tools, {}, tools_schema=[_FINISH_TOOL],
    )


class TestStopAbortsSilentStream:
    """A Stop during a quiet request must unblock the agent at once."""

    def test_stop_unblocks_silent_stream_quickly(
        self, monkeypatch: pytest.MonkeyPatch, silent_server: _SilentState,
    ) -> None:
        """The production wedge: headers arrive, then nothing.

        Before the fix this call sat for the full 120s stall window
        ignoring the stop event, which is what made the button look
        dead for three minutes.
        """
        model = _make_model(monkeypatch, silent_server.url)
        error, elapsed = _call_with_stop(
            _anthropic_turn(model), silent_server.serving, silent_server,
        )
        assert isinstance(error, KeyboardInterrupt), f"got {error!r}"
        assert elapsed < 5.0, f"stop took {elapsed:.1f}s to land"

    def test_stop_is_not_reported_as_a_retryable_stall(
        self, monkeypatch: pytest.MonkeyPatch, silent_server: _SilentState,
    ) -> None:
        """A user stop must not look like a transient provider stall.

        ``KISSAgent._run_agentic_loop`` retries ``TimeoutError``, so
        reusing the stall error here would re-ask the model and keep the
        stopped task alive.
        """
        model = _make_model(monkeypatch, silent_server.url)
        error, _elapsed = _call_with_stop(
            _anthropic_turn(model), silent_server.serving, silent_server,
        )
        assert not isinstance(error, TimeoutError)
        assert "stop" in str(error).lower()

    def test_stop_mid_thinking_closes_the_thinking_bracket(
        self, monkeypatch: pytest.MonkeyPatch, silent_server: _SilentState,
    ) -> None:
        """A stop after thinking started must close the bracket.

        Otherwise the UI keeps rendering everything as "thinking" after
        the task has already ended.
        """
        silent_server.mode = "think_then_silent"
        thinking = _Thinking()
        tokens: list[str] = []
        model = _make_model(
            monkeypatch,
            silent_server.url,
            token_callback=tokens.append,
            thinking_callback=thinking,
        )
        error, _elapsed = _call_with_stop(
            _anthropic_turn(model), thinking.started, silent_server,
        )
        assert isinstance(error, KeyboardInterrupt), f"got {error!r}"
        assert "Let me think…" in "".join(tokens)
        assert thinking.calls == [True, False]

    def test_unstopped_silent_stream_still_stalls_out(
        self, monkeypatch: pytest.MonkeyPatch, silent_server: _SilentState,
    ) -> None:
        """Watching the stop event must not disarm the stall watchdog."""
        monkeypatch.setenv("ANTHROPIC_BASE_URL", silent_server.url.removesuffix("/v1"))
        model = AnthropicModel(
            _MODEL,
            api_key="test-key",
            model_config={"stream_stall_timeout": 1.5},
        )
        model.initialize("Use one browser profile in web_use_tool.py.")
        printer = JsonPrinter()
        printer._thread_local.stop_event = threading.Event()
        try:
            with pytest.raises(TimeoutError, match="stalled"):
                model.generate_and_process_with_tools(
                    {}, tools_schema=[_FINISH_TOOL],
                )
        finally:
            printer._thread_local.stop_event = None


def _openai_reasoning_chunk() -> bytes:
    """One Chat Completions chunk carrying a reasoning delta."""
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "model": "gpt-stop-under-test",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me think…",
                },
                "finish_reason": None,
            },
        ],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


class _OpenAISilentHandler(_SilentHandler):
    """Sends one reasoning chunk, then never speaks again."""

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        if length:
            self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(_openai_reasoning_chunk())
        self.wfile.flush()
        self.state.serving.set()
        self.state.stop.wait(timeout=120.0)


@pytest.fixture
def openai_silent_server() -> Iterator[_SilentState]:
    """A local OpenAI endpoint that starts thinking and then goes quiet."""
    yield from _serve_silent(_OpenAISilentHandler)


class TestStopAbortsSilentOpenAIStream:
    """The OpenAI adapters must honour Stop too, not only Anthropic.

    ``generate_and_process_with_tools`` is the call Sorcar's agentic loop
    makes, and its client is built with a 1800-second timeout — half an
    hour of a dead-looking Stop button for anyone on an OpenAI-compatible
    provider.
    """

    def _run(self, server: _SilentState) -> tuple[BaseException | None, list[bool]]:
        """Stop a wedged tool-calling turn, returning its error/callbacks."""
        from kiss.core.models.openai_compatible_model import (
            OpenAICompatibleModel,
        )

        thinking = _Thinking()
        model = OpenAICompatibleModel(
            "gpt-stop-under-test",
            base_url=server.url,
            api_key="test-key",
            token_callback=lambda _t: None,
            thinking_callback=thinking,
        )
        model.initialize("Use one browser profile in web_use_tool.py.")

        def dummy() -> str:
            """Dummy tool."""
            return "ok"

        turn = functools.partial(model.generate_and_process_with_tools, {"dummy": dummy})
        error, _elapsed = _call_with_stop(turn, thinking.started, server)
        return error, thinking.calls

    def test_stop_unblocks_the_tool_calling_stream(
        self, openai_silent_server: _SilentState,
    ) -> None:
        """The agentic path must abort, not wait out the client timeout."""
        error, _thinking = self._run(openai_silent_server)
        assert isinstance(error, KeyboardInterrupt), f"got {error!r}"

    def test_stop_closes_the_thinking_bracket(
        self, openai_silent_server: _SilentState,
    ) -> None:
        """A stop mid-thinking must not leave the UI stuck in "thinking"."""
        _error, thinking = self._run(openai_silent_server)
        assert thinking == [True, False], thinking
