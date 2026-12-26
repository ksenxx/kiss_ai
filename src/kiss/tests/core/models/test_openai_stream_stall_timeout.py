# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: OpenAI-compatible streams must time out when they stall.

Audit findings 01/F1 and 02/R1.  ``model_config["stream_stall_timeout"]``
was accepted, documented and popped off the request kwargs by both
OpenAI-compatible transports — and read by neither.  Both called
``stop_aware_events`` without ``stall_timeout``, so the watchdog's stall
branch was disabled, and ``stop_aware_events`` never read
``watchdog.stalled`` either: even if a stall *had* been detected, the
aborted socket ends the iterator at EOF and the adapter would have
returned its partial text as a successful completion.

A wedged gateway that keeps the connection alive without emitting events
therefore held the agent for the client's full 1800-second timeout, while
the identical wedge on ``anthropic_model`` is aborted after
``stream_stall_timeout`` seconds with a retryable ``TimeoutError``.

No mocks: a real ``ThreadingHTTPServer`` streams genuine SSE bytes to the
real OpenAI SDK and then goes quiet, exactly like the wedged provider.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Generator
from functools import partial
from typing import Any

import httpx2
import pytest
from openai import APIConnectionError

from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.core.models.stream_abort import StreamAbortWatchdog
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    delta_chunk,
    finish_tool_schema,
    responses_event,
    run_bounded,
)
from kiss.tests.server.pause import Pause

_STALL_TIMEOUT = 2.0
_DEADLINE = 20.0
_MODEL = "gpt-stall-under-test"
_CHAT_PATH = "/v1/chat/completions"
_delta_chunk = partial(delta_chunk, "chatcmpl-stall", _MODEL)


class _StallPolicy:
    """Serves a couple of deltas and then holds the connection open."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.release = threading.Event()

    def __call__(self, request: Request) -> Reply:
        """Return the scripted partial stream, then wedge."""
        return Reply(sse_chunks=self.chunks, hold=self.release)


_CHAT_CHUNKS = [
    _delta_chunk({"role": "assistant", "content": "partial "}),
    _delta_chunk({"content": "answer"}),
]

_RESPONSES_CHUNKS = [
    responses_event(
        "response.created",
        {"response": {"id": "resp_stall", "status": "in_progress", "output": []}},
    ),
    responses_event(
        "response.output_text.delta",
        {"item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": "partial"},
    ),
]


@pytest.fixture
def chat_stall_server() -> Generator[tuple[ScriptedOpenAIServer, _StallPolicy]]:
    """A Chat Completions endpoint that streams two deltas and then wedges."""
    policy = _StallPolicy(_CHAT_CHUNKS)
    with ScriptedOpenAIServer(policy) as server:
        yield server, policy
        policy.release.set()


@pytest.fixture
def responses_stall_server() -> Generator[tuple[ScriptedOpenAIServer, _StallPolicy]]:
    """A Responses endpoint that streams one delta and then wedges."""
    policy = _StallPolicy(_RESPONSES_CHUNKS)
    with ScriptedOpenAIServer(policy) as server:
        yield server, policy
        policy.release.set()


def _run_with_deadline(call: Any) -> tuple[BaseException | None, float]:
    """Run *call* on a worker thread bounded by the test deadline.

    Args:
        call: A zero-argument callable performing the model turn.

    Returns:
        ``(exception_or_None, elapsed_seconds)``.  Fails the test when
        the call is still running at the deadline, which is the pre-fix
        behaviour (it would sit there for the client's 1800s timeout).
    """
    started = time.monotonic()
    [error] = run_bounded(call, deadline=_DEADLINE)
    return error, time.monotonic() - started


def _assert_stalled(
    error: BaseException | None, elapsed: float, server: ScriptedOpenAIServer, path: str
) -> None:
    """Assert the turn's one request, to *path*, failed as a retryable stall, promptly.

    One request: a stream that never opened is re-sent once by the
    client, so a second request would be a header timeout, not a stall.

    Args:
        error: The exception the turn raised, if any.
        elapsed: Seconds the turn took.
        server: The endpoint the turn streamed from.
        path: The route the request must have reached.
    """
    assert isinstance(error, TimeoutError), f"got {error!r}"
    assert "stream_stall_timeout" in str(error)
    assert elapsed < _DEADLINE / 2, f"stall took {elapsed:.1f}s to surface"
    assert [request.path for request in server.requests] == [path]


class TestChatCompletionsStallTimeout:
    """v1 (Chat Completions) must honour ``stream_stall_timeout``."""

    def test_toolless_stream_stalls_out(
        self, chat_stall_server: tuple[ScriptedOpenAIServer, _StallPolicy]
    ) -> None:
        """``generate()`` must raise instead of returning partial text."""
        server, _policy = chat_stall_server
        tokens: list[str] = []
        model = OpenAICompatibleModel(
            _MODEL,
            base_url=server.base_url,
            api_key="test-key",
            model_config={"stream_stall_timeout": _STALL_TIMEOUT},
            token_callback=tokens.append,
        )
        model.initialize("Say something.")
        error, elapsed = _run_with_deadline(model.generate)
        _assert_stalled(error, elapsed, server, _CHAT_PATH)
        assert "".join(tokens) == "partial answer"

    def test_tool_calling_stream_stalls_out(
        self, chat_stall_server: tuple[ScriptedOpenAIServer, _StallPolicy]
    ) -> None:
        """The agentic path (tools attached) must stall out too."""
        server, _policy = chat_stall_server
        tokens: list[str] = []
        model = OpenAICompatibleModel(
            _MODEL,
            base_url=server.base_url,
            api_key="test-key",
            model_config={"stream_stall_timeout": _STALL_TIMEOUT},
            token_callback=tokens.append,
        )
        model.initialize("Use the finish tool.")
        error, elapsed = _run_with_deadline(
            lambda: model.generate_and_process_with_tools(
                {}, tools_schema=finish_tool_schema()
            )
        )
        _assert_stalled(error, elapsed, server, _CHAT_PATH)
        assert "".join(tokens) == "partial answer"


class TestResponsesStallTimeout:
    """v2 (Responses API) must honour ``stream_stall_timeout`` as well."""

    def test_responses_stream_stalls_out(
        self, responses_stall_server: tuple[ScriptedOpenAIServer, _StallPolicy]
    ) -> None:
        """A wedged ``/v1/responses`` stream must raise, not hang."""
        server, _policy = responses_stall_server
        tokens: list[str] = []
        model = OpenAICompatibleModel2(
            _MODEL,
            base_url=server.base_url,
            api_key="test-key",
            model_config={"stream_stall_timeout": _STALL_TIMEOUT},
            token_callback=tokens.append,
        )
        model.initialize("Say something.")
        error, elapsed = _run_with_deadline(model.generate)
        _assert_stalled(error, elapsed, server, "/v1/responses")
        assert "".join(tokens) == "partial"


class _SlowConsumer:
    """A token callback whose first token blocks until the watchdog aborts the stall.

    The whole SSE body is already buffered by the transport, so the
    watchdog stalls (no event reaches it while the consumer is busy) and
    aborts a stream that then still finishes cleanly from the buffer.
    That is the path where an aborted stall reaches the caller as EOF
    rather than as a transport error — the case that used to be reported
    as a silently truncated success.
    """

    def __init__(self) -> None:
        """Start with no tokens and the abort not yet reached."""
        self.aborting = threading.Event()
        self.tokens: list[str] = []

    def __call__(self, token: str) -> None:
        """Record the token, the first one once the stall's abort is under way (bounded)."""
        if not self.tokens:
            self.aborting.wait(_DEADLINE)
        self.tokens.append(token)


def _shutting_down_a_stall(
    aborting: threading.Event, base_url: str, frame_locals: dict[str, Any]
) -> bool:
    """Note a stalled stream's socket shutdown and let it go on: a *matching* of :class:`Pause`.

    The shutdown runs under the lock the caller's disarm takes, so from
    here on the stall verdict can no longer be withdrawn.  The hook sees
    every thread's watchdogs: only a stall of a stream from *base_url*
    counts, and a watchdog of a stream with no HTTP response is let go
    untouched.
    """
    watchdog = frame_locals["self"]
    response = getattr(watchdog._stream, "response", None)
    if (
        watchdog.stalled
        and isinstance(response, httpx2.Response)
        and str(response.request.url).startswith(base_url + "/")
    ):
        aborting.set()
    return False


def _buffered_stream(request: Request) -> Reply:
    """Answer with the whole stream in one complete, buffered body."""
    return Reply(
        sse_chunks=[*_CHAT_CHUNKS, _delta_chunk({}, "stop"), b"data: [DONE]\n\n"]
    )


def _crashing_stream(request: Request) -> Reply:
    """Answer with a body that stops arriving halfway through."""
    return Reply(sse_chunks=[*_CHAT_CHUNKS, b"data: [DONE]\n\n"], truncate_after=1)


class TestStallIsReportedEvenWithoutATransportError:
    """A stalled stream that ends at EOF must still raise."""

    def test_slow_consumer_stall_is_not_a_silent_truncation(self) -> None:
        """The partial text must not be returned as a completion."""
        consumer = _SlowConsumer()
        with (
            ScriptedOpenAIServer(_buffered_stream) as server,
            Pause(
                StreamAbortWatchdog._shutdown_socket.__code__,
                partial(_shutting_down_a_stall, consumer.aborting, server.base_url),
            ),
        ):
            model = OpenAICompatibleModel(
                _MODEL,
                base_url=server.base_url,
                api_key="test-key",
                model_config={"stream_stall_timeout": _STALL_TIMEOUT},
                token_callback=consumer,
            )
            model.initialize("Say something.")
            error, elapsed = _run_with_deadline(model.generate)
        assert consumer.aborting.is_set(), "the watchdog never aborted the stalled stream"
        assert consumer.tokens[0] == "partial "
        _assert_stalled(error, elapsed, server, _CHAT_PATH)


class TestUnrelatedStreamErrorsPropagate:
    """Only stops and stalls are translated; everything else is raised."""

    def test_provider_crash_is_not_disguised(self) -> None:
        """A truncated body must surface as the transport's own error."""
        tokens: list[str] = []
        with ScriptedOpenAIServer(_crashing_stream) as server:
            model = OpenAICompatibleModel(
                _MODEL,
                base_url=server.base_url,
                api_key="test-key",
                model_config={"stream_stall_timeout": 120.0},
                token_callback=tokens.append,
            )
            model.initialize("Say something.")
            error, _elapsed = _run_with_deadline(model.generate)
        assert tokens == ["partial "]
        assert len(server.requests) == 1
        # OpenAI 3 wraps transport errors, even after the stream has started.
        assert isinstance(error, APIConnectionError), (
            f"a provider crash was not raised as the transport's error: {error!r}"
        )
        assert isinstance(error.__cause__, httpx2.RemoteProtocolError)
        assert model.conversation[-1]["role"] == "user"


class TestStallTimeoutIsConfigurable:
    """The default must stay the shared 180s, and be overridable."""

    def test_default_and_override(self) -> None:
        """An unset key uses the module default; a set key wins."""
        from kiss.core.models.stream_abort import DEFAULT_STREAM_STALL_TIMEOUT

        default_model = OpenAICompatibleModel(
            _MODEL, base_url="http://127.0.0.1:1/v1", api_key="k",
        )
        assert default_model._stream_stall_timeout == DEFAULT_STREAM_STALL_TIMEOUT
        tuned = OpenAICompatibleModel2(
            _MODEL,
            base_url="http://127.0.0.1:1/v1",
            api_key="k",
            model_config={"stream_stall_timeout": 5},
        )
        assert tuned._stream_stall_timeout == 5.0
