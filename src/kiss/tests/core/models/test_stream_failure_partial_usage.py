# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: usage observed before a streaming failure is billed once.

A provider bills a streamed generation as soon as it reports usage.  When
the stream then stalls (no terminal ``[DONE]`` / ``message_stop`` / EOF),
the adapter raises a retryable ``TimeoutError``; ``KISSAgent`` bills the
failed call through :meth:`Model.take_partial_usage_response`.  The
Chat Completions, Gemini and Anthropic adapters used to drop the usage
they had already seen, so the spend vanished from the task's cost.

Each test drives the real SDK against a real local SSE server (no mocks):
usage-bearing frames are written, then the connection is held open until
``stream_stall_timeout`` fires.  The observed usage must be returned by
``take_partial_usage_response()`` exactly once; after a successful turn
nothing may be left there (no double billing).
"""

from __future__ import annotations

import io
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler
from typing import Any, ClassVar

import pytest

from kiss.core import stop_signal
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.gemini_model import GeminiModel
from kiss.core.models.model import Model
from kiss.core.models.model_info import calculate_cost
from kiss.core.models.openai_compatible_model import OpenAICompatibleBase, OpenAICompatibleModel
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.core.print_to_console import ConsolePrinter
from kiss.server.json_printer import JsonPrinter
from kiss.tests.core.models.anthropic_sse_harness import sse, text_message_stream
from kiss.tests.core.models.gemini_sse_harness import (
    GeminiScript,
    chunk,
    text_part,
)
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    chat_chunk,
    responses_event,
    serve_loopback,
)

_STALL_TIMEOUT = 1.0


class _Policy:
    """Answers with fixed SSE chunks, optionally holding the stream open."""

    def __init__(self, chunks: list[bytes], hold: bool) -> None:
        self.chunks = chunks
        self.release = threading.Event() if hold else None

    def __call__(self, request: Request) -> Reply:
        """Return the scripted reply."""
        return Reply(sse_chunks=self.chunks, hold=self.release)


@contextmanager
def _serve(chunks: list[bytes], hold: bool) -> Iterator[ScriptedOpenAIServer]:
    """Run a scripted SSE server, releasing any held stream on teardown."""
    policy = _Policy(chunks, hold)
    with ScriptedOpenAIServer(policy) as server:
        try:
            yield server
        finally:
            if policy.release is not None:
                policy.release.set()


def _assert_stall_billed_once(model: Model, expected: tuple[int, int]) -> None:
    """Generate, expect a stall, and check the observed usage is billed once."""
    with pytest.raises(TimeoutError):
        model.generate()
    partial = model.take_partial_usage_response()
    assert partial is not None, "usage seen before the stall was dropped"
    counts = model.extract_input_output_token_counts_from_response(partial)
    assert counts[:2] == expected
    assert model.take_partial_usage_response() is None


# ---------------------------------------------------------------- OpenAI

_OPENAI_MODEL = "gpt-partial-usage-under-test"


def _chat(choices: list[dict[str, Any]], usage: dict[str, int] | None = None) -> bytes:
    payload: dict[str, Any] = {
        "id": "chatcmpl-usage",
        "object": "chat.completion.chunk",
        "model": _OPENAI_MODEL,
        "choices": choices,
    }
    if usage is not None:
        payload["usage"] = usage
    return chat_chunk(payload)


_CHAT_CHUNKS = [
    _chat([{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}]),
    _chat([], usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}),
]


def _openai_model(server: ScriptedOpenAIServer) -> OpenAICompatibleModel:
    model = OpenAICompatibleModel(
        _OPENAI_MODEL,
        base_url=server.base_url,
        api_key="test-key",
        model_config={"stream_stall_timeout": _STALL_TIMEOUT},
        token_callback=lambda _t: None,
    )
    model.initialize("Say hi.")
    return model


def test_openai_stall_after_usage_bills_observed_usage() -> None:
    with _serve(_CHAT_CHUNKS, hold=True) as server:
        _assert_stall_billed_once(_openai_model(server), (11, 7))


def test_openai_success_leaves_no_partial_usage() -> None:
    # A finished turn carries its ``finish_reason`` before the usage
    # chunk, as OpenAI sends it; the stall cases above stay finish-less
    # (the adapter stops reading once finish_reason and usage are in).
    finish = _chat([{"index": 0, "delta": {}, "finish_reason": "stop"}])
    chunks = [_CHAT_CHUNKS[0], finish, _CHAT_CHUNKS[1], b"data: [DONE]\n\n"]
    with _serve(chunks, hold=False) as server:
        model = _openai_model(server)
        text, response = model.generate()
        assert text == "hi"
        assert model.extract_input_output_token_counts_from_response(response)[:2] == (11, 7)
        assert model.take_partial_usage_response() is None


# ---------------------------------------------------------------- Gemini

_GEMINI_CHUNKS = [
    chunk(
        [text_part("hi")],
        usage={"promptTokenCount": 13, "candidatesTokenCount": 5, "totalTokenCount": 18},
    ),
]


def _gemini_model(monkeypatch: pytest.MonkeyPatch, base_url: str) -> GeminiModel:
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", base_url)
    model = GeminiModel(
        "gemini-partial-usage-under-test",
        api_key="test-key",
        model_config={"stream_stall_timeout": _STALL_TIMEOUT},
        token_callback=lambda _t: None,
    )
    model.initialize("Say hi.")
    return model


def test_gemini_stall_after_usage_bills_observed_usage(
    monkeypatch: pytest.MonkeyPatch, gemini_endpoint: tuple[str, GeminiScript]
) -> None:
    base_url, script = gemini_endpoint
    script.play(_GEMINI_CHUNKS, after="silent")
    _assert_stall_billed_once(_gemini_model(monkeypatch, base_url), (13, 5))


def test_gemini_success_leaves_no_partial_usage(
    monkeypatch: pytest.MonkeyPatch, gemini_endpoint: tuple[str, GeminiScript]
) -> None:
    base_url, script = gemini_endpoint
    script.play([*_GEMINI_CHUNKS, chunk([], finish_reason="STOP")], after="close")
    model = _gemini_model(monkeypatch, base_url)
    text, response = model.generate()
    assert text == "hi"
    assert model.extract_input_output_token_counts_from_response(response)[:2] == (13, 5)
    assert model.take_partial_usage_response() is None


# ---------------------------------------------------------------- Anthropic

_ANTHROPIC_MODEL = "claude-partial-usage-under-test"


def _anthropic_stream() -> list[bytes]:
    """A full turn with input 20 + cache read 6, and output 9 at message_delta."""
    chunks = text_message_stream("hi", _ANTHROPIC_MODEL)
    chunks[0] = chunks[0].replace(
        b'"usage": {"input_tokens": 3, "output_tokens": 1}',
        b'"usage": {"input_tokens": 20, "output_tokens": 1, "cache_read_input_tokens": 6}',
    )
    chunks[4] = sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
    )
    return chunks


def _anthropic_model(
    monkeypatch: pytest.MonkeyPatch, server: ScriptedOpenAIServer
) -> AnthropicModel:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.base_url.removesuffix("/v1"))
    model = AnthropicModel(
        _ANTHROPIC_MODEL,
        api_key="test-key",
        model_config={"stream_stall_timeout": _STALL_TIMEOUT},
        token_callback=lambda _t: None,
    )
    model.initialize("Say hi.")
    return model


def test_anthropic_stall_after_usage_bills_observed_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Everything up to message_delta, then silence instead of message_stop.
    with _serve(_anthropic_stream()[:5], hold=True) as server:
        model = _anthropic_model(monkeypatch, server)
        with pytest.raises(TimeoutError):
            model.generate()
        partial = model.take_partial_usage_response()
        assert partial is not None, "usage seen before the stall was dropped"
        counts = model.extract_input_output_token_counts_from_response(partial)
        assert counts[:3] == (20, 9, 6)
        assert model.take_partial_usage_response() is None


def test_anthropic_success_leaves_no_partial_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _serve(_anthropic_stream(), hold=False) as server:
        model = _anthropic_model(monkeypatch, server)
        text, response = model.generate()
        assert text == "hi"
        assert model.extract_input_output_token_counts_from_response(response)[:3] == (20, 9, 6)
        assert model.take_partial_usage_response() is None


# ---------------------------------------------------------------- Stop in KISSAgent

_PRICED_MODEL = "gpt-4o-mini"


def _usage_seen(model: Model) -> bool:
    """Whether the adapter has consumed the current call's usage chunk."""
    return model._rejected_response is not None


def _press_stop_when(
    ready: Callable[[], bool], stop: threading.Event, reached: threading.Event
) -> None:
    """Press Stop once *ready()* holds; after 10 s press it anyway, leaving *reached* unset."""
    deadline = time.monotonic() + 10.0
    while not ready():
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
    else:
        reached.set()
    stop.set()


def _join_stop_watcher(watcher: threading.Thread, reached: threading.Event) -> None:
    """Join the Stop watcher (bounded) and fail if it pressed Stop too early."""
    watcher.join(15)
    assert not watcher.is_alive(), "the Stop watcher did not finish"
    assert reached.is_set(), "Stop was pressed before the stream reached its rendezvous"


def _run_agent_until_stop(model_name: str, is_agentic: bool) -> tuple[KISSAgent, Model]:
    """Run a real agent on a held stream and press Stop once usage arrives.

    Asserts the run ends with the Stop's ``KeyboardInterrupt``.
    """
    config = {"stream_stall_timeout": 10.0}
    with _serve(_CHAT_CHUNKS, hold=True) as server:
        model = OpenAICompatibleModel(
            model_name,
            base_url=server.base_url,
            api_key="test-key",
            model_config=dict(config),
        )
        agent = KISSAgent("stop-bills-partial-usage")
        agent.model = model
        stop = threading.Event()
        reached = threading.Event()
        watcher = threading.Thread(
            target=_press_stop_when, args=(partial(_usage_seen, model), stop, reached)
        )
        stop_signal.set_thread_stop_event(stop)
        watcher.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                agent.run(
                    model_name,
                    "Say hi.",
                    is_agentic=is_agentic,
                    model_config=dict(config),
                    # A printer gives the adapter a token callback, so it streams.
                    printer=ConsolePrinter(file=io.StringIO()),
                )
        finally:
            stop_signal.set_thread_stop_event(None)
            _join_stop_watcher(watcher, reached)
    assert agent.model is model, "the pre-built adapter was not reused"
    return agent, model


@pytest.mark.parametrize("is_agentic", [False, True])
def test_agent_stop_after_usage_bills_observed_usage_once(is_agentic: bool) -> None:
    """A user Stop mid-stream bills the usage seen so far to the stopped run."""
    agent, model = _run_agent_until_stop(_PRICED_MODEL, is_agentic)
    assert agent.total_tokens_used == 18
    assert agent.budget_used == pytest.approx(calculate_cost(_PRICED_MODEL, 11, 7))
    assert model.take_partial_usage_response() is None


@pytest.mark.parametrize("is_agentic", [False, True])
def test_agent_stop_on_unpriced_model_still_raises_the_stop(is_agentic: bool) -> None:
    """Billing an unpriced model raises KISSError; the Stop must still win."""
    agent, model = _run_agent_until_stop(_OPENAI_MODEL, is_agentic)
    assert agent.budget_used == 0.0
    assert model.take_partial_usage_response() is None


# ------------------------------------------- Stop emits the call's llm_call event


_TASK_ID = "t-stop-llm-call"


def _recording_printer() -> JsonPrinter:
    """A real JsonPrinter recording the events of one task."""
    printer = JsonPrinter()
    printer._thread_local.task_id = _TASK_ID
    printer.start_recording()
    return printer


def _text_streamed(printer: JsonPrinter) -> bool:
    """Whether the printer has recorded a streamed text token."""
    events = printer.peek_recording_for_task(_TASK_ID)
    return any(e["type"] == "text_delta" for e in events)


def _tool_call_chunks(usage: dict[str, int]) -> list[bytes]:
    """One streamed ``echo`` tool call, its ``finish_reason`` and its usage chunk."""
    call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "echo", "arguments": '{"text": "x"}'},
    }
    return [
        _chat([{"index": 0, "delta": {"role": "assistant", "tool_calls": [call]},
                "finish_reason": None}]),
        _chat([{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]),
        _chat([], usage=usage),
    ]


def echo(text: str) -> str:
    """Return *text* unchanged.

    Args:
        text: Any text.

    Returns:
        The same text.
    """
    return text


class _StepsPolicy:
    """Serves scripted replies in order; the last one is held open."""

    def __init__(self, replies: list[list[bytes]]) -> None:
        self.replies = replies
        self.count = 0
        self.release = threading.Event()

    def __call__(self, request: Request) -> Reply:
        """Return the next scripted reply."""
        chunks = self.replies[min(self.count, len(self.replies) - 1)]
        self.count += 1
        held = self.count >= len(self.replies)
        return Reply(sse_chunks=chunks, hold=self.release if held else None)


def _run_stopped(
    replies: list[list[bytes]], is_agentic: bool, after_usage: bool
) -> tuple[KISSAgent, list[dict]]:
    """Run a real agent whose last streamed call is stopped mid-stream.

    Stop is pressed once the held last call's usage was consumed
    (*after_usage*) or, when that call carries no usage, once its text
    token was streamed (no earlier call streams text).

    Returns:
        The agent and the events its printer recorded.
    """
    config = {"stream_stall_timeout": 10.0}
    policy = _StepsPolicy(replies)
    printer = _recording_printer()
    with ScriptedOpenAIServer(policy) as server:
        model = OpenAICompatibleModel(
            _PRICED_MODEL,
            base_url=server.base_url,
            api_key="test-key",
            model_config=dict(config),
        )
        agent = KISSAgent("stop-emits-llm-call")
        agent.model = model
        stop = threading.Event()
        reached = threading.Event()
        ready = partial(_usage_seen, model) if after_usage else partial(_text_streamed, printer)
        watcher = threading.Thread(target=_press_stop_when, args=(ready, stop, reached))
        stop_signal.set_thread_stop_event(stop)
        watcher.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                agent.run(
                    _PRICED_MODEL,
                    "Say hi.",
                    is_agentic=is_agentic,
                    tools=[echo] if is_agentic else None,
                    model_config=dict(config),
                    printer=printer,
                )
        finally:
            stop_signal.set_thread_stop_event(None)
            policy.release.set()
            _join_stop_watcher(watcher, reached)
    return agent, printer.stop_recording()


def _llm_calls(events: list[dict]) -> list[dict]:
    return [e for e in events if e["type"] == "llm_call"]


@pytest.mark.parametrize("is_agentic", [False, True])
def test_stopped_call_with_usage_emits_its_llm_call(is_agentic: bool) -> None:
    """The spend billed for a stopped call has its own ``llm_call`` record."""
    agent, events = _run_stopped([_CHAT_CHUNKS], is_agentic, after_usage=True)
    (call,) = _llm_calls(events)
    assert (call["input_tokens"], call["output_tokens"]) == (11, 7)
    assert call["cost"] == pytest.approx(calculate_cost(_PRICED_MODEL, 11, 7))
    assert call["cost"] == pytest.approx(agent.budget_used)


def test_stop_before_usage_emits_no_stale_llm_call() -> None:
    """A call stopped before any usage repeats no earlier call's record."""
    usage = {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
    agent, events = _run_stopped(
        [_tool_call_chunks(usage), _CHAT_CHUNKS[:1]], is_agentic=True, after_usage=False
    )
    (call,) = _llm_calls(events)
    assert (call["input_tokens"], call["output_tokens"]) == (20, 5)
    assert agent.budget_used == pytest.approx(calculate_cost(_PRICED_MODEL, 20, 5))
    assert agent.last_call_usage is None


# ------------------------------------------- OpenRouter's generation record

_OPENROUTER_MODEL = "openrouter/moonshotai/kimi-k3.2-flash"
_FINISH = _chat([{"index": 0, "delta": {}, "finish_reason": "stop"}])
_NOT_YET = (404, b"{}")
_RECORD = (
    200,
    b'{"data": {"total_cost": 0.0125, "native_tokens_prompt": 3000,'
    b' "native_tokens_completion": 4}}',
)
_USAGE = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
_CREATED = responses_event(
    "response.created", {"response": {"id": "gen-2", "status": "in_progress", "output": []}}
)
_RESPONSE = {
    "id": "gen-2",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "hi", "annotations": []}],
        }
    ],
    "usage": _USAGE,
}
_COMPLETED = responses_event("response.completed", {"response": _RESPONSE})


def _failed(usage: dict[str, int] | None) -> bytes:
    """The ``response.failed`` event of generation ``gen-2``, with or without usage."""
    failed: dict[str, Any] = {"id": "gen-2", "status": "failed", "output": [], "usage": usage}
    return responses_event("response.failed", {"response": failed})


class _OpenRouter(BaseHTTPRequestHandler):
    """A loopback OpenRouter: scripted replies and generation records.

    A reply is an event stream, or JSON when the request asks for no
    stream, and is closed after its last chunk; a record is answered once
    ``record_gate``, if any, is set, and a ``None`` record drops the
    connection unanswered.
    """

    streams: ClassVar[list[list[bytes]]] = []
    records: ClassVar[list[tuple[int, bytes] | None]] = []
    asked: ClassVar[list[str]] = []
    keys: ClassVar[set[str | None]] = set()
    record_gate: ClassVar[threading.Event | None] = None

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the test output quiet."""

    def do_POST(self) -> None:
        """Send the next scripted reply."""
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        kind = "text/event-stream" if asked.get("stream") else "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        for data in self.streams.pop(0):
            self.wfile.write(data)
            self.wfile.flush()

    def do_GET(self) -> None:
        """Answer the next request for a generation record."""
        if self.record_gate is not None:
            self.record_gate.wait(10.0)
        self.asked.append(self.path)
        self.keys.add(self.headers["Authorization"])
        reply = self.records.pop(0) if self.records else _NOT_YET
        if reply is not None:
            self.send_response(reply[0])
            self.send_header("Content-Length", str(len(reply[1])))
            self.end_headers()
            self.wfile.write(reply[1])


def _ignore_token(_token: str) -> None:
    """A token callback, so the adapter streams."""


@contextmanager
def _openrouter(
    streams: list[list[bytes]],
    records: list[tuple[int, bytes] | None],
    model_name: str = _OPENROUTER_MODEL,
    transport: type[OpenAICompatibleBase] = OpenAICompatibleModel,
) -> Iterator[OpenAICompatibleBase]:
    """Serve *streams* and *records* on loopback and yield a model that streams from there."""
    _OpenRouter.streams, _OpenRouter.records, _OpenRouter.asked = list(streams), list(records), []
    _OpenRouter.keys.clear()
    _OpenRouter.record_gate = None
    with serve_loopback(_OpenRouter) as base_url:
        model = transport(
            model_name,
            base_url=base_url,
            api_key="test-key",
            model_config={"stream_stall_timeout": 10.0},
            token_callback=_ignore_token,
        )
        model.generation_record_waits = (0.01,) * 4
        model.initialize("Say hi.")
        yield model


def _record_billed(model: Model) -> tuple[float, int]:
    """What generation records credited to *model*, once every lookup has ended."""
    for thread in threading.enumerate():
        if thread.name == "openrouter-generation-record":
            thread.join(timeout=10.0)
            assert not thread.is_alive(), "a generation record lookup did not end"
    _, cost, tokens = model.helper_usage()
    return cost, tokens


@pytest.mark.parametrize(
    ("records", "billed", "asked"),
    [
        # Not there yet, a dropped connection, a busy gateway, then the record.
        ([_NOT_YET, None, (503, b"{}"), _RECORD], (0.0125, 3004), 4),
        # Refused, or a reply that is no record: asked once, nothing billed.
        ([(403, b"{}")], (0.0, 0), 1),
        ([(200, b"[]")], (0.0, 0), 1),
        # Never there: asked once per wait.
        ([], (0.0, 0), 4),
        # Another generation's record, one without a cost, one with a negative count.
        ([(200, b'{"data": {"id": "gen-other", "total_cost": 0.99}}')], (0.0, 0), 1),
        ([(200, b'{"data": {"total_cost": "0.99", "native_tokens_prompt": 2000}}')], (0.0, 0), 1),
        ([(200, b'{"data": {"total_cost": 0.99, "native_tokens_prompt": -0.5}}')], (0.0, 0), 1),
    ],
)
def test_openrouter_stream_cut_before_usage_is_billed_from_its_generation_record(
    records: list[tuple[int, bytes] | None], billed: tuple[float, int], asked: int
) -> None:
    """A stream that ends before its usage chunk costs what OpenRouter's record of it says."""
    with _openrouter([[_CHAT_CHUNKS[0]]], records) as model:
        with pytest.raises(KISSError, match="without a finish_reason"):
            model.generate()
        assert model.take_partial_usage_response() is None
        # The record is asked of the endpoint the stream ran on, whatever
        # the adapter is bound to by then.
        model.base_url, model.api_key = "http://127.0.0.1:9/v1", "another-key"
        assert _record_billed(model) == pytest.approx(billed)
        assert _OpenRouter.asked == ["/v1/generation?id=chatcmpl-usage"] * asked


@pytest.mark.parametrize(
    ("model_name", "transport", "stream", "billed"),
    [
        # A complete answer whose usage chunk was lost with the connection.
        (_OPENROUTER_MODEL, OpenAICompatibleModel, [_CHAT_CHUNKS[0], _FINISH], (0.0125, 3004)),
        # Reported usage is the bill, and only OpenRouter keeps such records.
        (
            _OPENROUTER_MODEL,
            OpenAICompatibleModel,
            [_CHAT_CHUNKS[0], _FINISH, _CHAT_CHUNKS[1]],
            (0.0, 0),
        ),
        (_OPENROUTER_MODEL, OpenAICompatibleModel2, [_CREATED, _COMPLETED], (0.0, 0)),
        (_OPENAI_MODEL, OpenAICompatibleModel, [_CHAT_CHUNKS[0], _FINISH], (0.0, 0)),
        # Usage that came first is the bill, whatever follows it.
        (
            _OPENROUTER_MODEL,
            OpenAICompatibleModel,
            [_CHAT_CHUNKS[1], _CHAT_CHUNKS[0], _FINISH],
            (0.0, 0),
        ),
    ],
)
def test_generation_record_bills_only_an_openrouter_answer_without_usage(
    model_name: str,
    transport: type[OpenAICompatibleBase],
    stream: list[bytes],
    billed: tuple[float, int],
) -> None:
    """An answer that finished is billed from the record only when its usage never came."""
    with _openrouter([stream], [_RECORD], model_name, transport) as model:
        assert model.generate()[0] == "hi"
        assert _record_billed(model) == pytest.approx(billed)
        # A later drain (the next call failing) finds no generation left to look up.
        assert model.take_partial_usage_response() is None
        assert _record_billed(model) == pytest.approx(billed)
        assert len(_OpenRouter.asked) == (1 if billed[0] else 0)


@pytest.mark.parametrize(
    ("ending", "asked"),
    [
        # Cut after its first event, or failed without saying what it used.
        ([], ["/v1/generation?id=gen-2"]),
        ([_failed(None)], ["/v1/generation?id=gen-2"]),
        # A failure that reports its usage is billed from that, also when
        # the SDK hands its payload over as a plain dict (a bare ``error``).
        ([_failed(_USAGE)], []),
        ([responses_event("error", {"message": "cut", "response": {"usage": _USAGE}})], []),
    ],
)
def test_openrouter_responses_stream_without_usage_is_billed_from_its_record(
    ending: list[bytes], asked: list[str]
) -> None:
    """The Responses transport, which serves most OpenRouter models, bills a cut stream too."""
    with _openrouter([[_CREATED, *ending]], [_RECORD], transport=OpenAICompatibleModel2) as model:
        with pytest.raises(KISSError):
            model.generate()
        partial_response = model.take_partial_usage_response()
        if isinstance(partial_response, dict):
            reported = partial_response.get("usage")
        else:
            reported = getattr(partial_response, "usage", None)
        assert (reported is None) == bool(asked)
        assert _record_billed(model) == pytest.approx((0.0125, 3004) if asked else (0.0, 0))
        assert _OpenRouter.asked == asked


@pytest.mark.parametrize("streamed", [True, False])
def test_undrained_cut_stream_is_never_charged_to_the_next_conversation(streamed: bool) -> None:
    """A cut stream nobody drained is looked up when the next request starts, for its own run."""
    answer = [_CREATED, _COMPLETED] if streamed else [json.dumps(_RESPONSE).encode()]
    with _openrouter([[_CREATED], answer], [_RECORD], transport=OpenAICompatibleModel2) as model:
        with pytest.raises(KISSError):
            model.generate()
        # The next run of an agent that keeps this adapter: a record of its
        # own and another key; without a token callback its request opens
        # no stream.
        model.reset_conversation()
        model.api_key = "another-key"
        if not streamed:
            model.rebind_callbacks(None, None)
        model.initialize("Say hi again.")
        assert model.generate()[0] == "hi"
        assert _record_billed(model) == (0.0, 0)
        assert _OpenRouter.asked == ["/v1/generation?id=gen-2"]
        assert _OpenRouter.keys == {"Bearer test-key"}


def test_cut_stream_of_a_delegated_tool_turn_is_billed_to_the_model_the_agent_holds() -> None:
    """A Chat adapter that sends a tool turn through Responses gets its delegate's bill."""
    tool = {
        "type": "function",
        "function": {
            "name": "hello",
            "description": "Say hello.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    with _openrouter([[_CREATED]], [_RECORD]) as model:
        model.model_config.update(use_responses_api=True, reasoning_effort="high")
        with pytest.raises(KISSError, match="without a terminal response.completed"):
            model.generate_and_process_with_tools({}, [tool])
        assert _record_billed(model) == pytest.approx((0.0125, 3004))


def _note_charge(
    charges: list[tuple[float, int, str, str]], cost: float, tokens: int, key: str, model: str
) -> None:
    """Record one late helper charge (``KISSAgent.late_helper_charge_hook``)."""
    charges.append((cost, tokens, key, model))


def test_agent_charges_a_run_its_cut_openrouter_stream_once_the_record_is_there() -> None:
    """A run that a cut stream ended is charged what OpenRouter billed, after it ended."""
    charges: list[tuple[float, int, str, str]] = []
    run_ended = threading.Event()
    with _openrouter([[_CREATED]], [_RECORD], transport=OpenAICompatibleModel2) as model:
        _OpenRouter.record_gate = run_ended
        agent = KISSAgent("cut-stream-is-billed")
        agent.model = model
        agent.late_helper_charge_hook = partial(_note_charge, charges)
        try:
            with pytest.raises(KISSError, match="without a terminal response.completed"):
                agent.run(
                    _OPENROUTER_MODEL,
                    "Say hi.",
                    is_agentic=False,
                    # The adapter's own configuration, so the run keeps the adapter.
                    model_config=dict(model.model_config),
                    printer=ConsolePrinter(file=io.StringIO()),
                )
        finally:
            run_ended.set()
        assert agent.model is model, "the pre-built adapter was not reused"
        _record_billed(model)
    assert charges == [(0.0125, 3004, "gen-2", _OPENROUTER_MODEL)]
    assert agent.budget_used == 0.0
