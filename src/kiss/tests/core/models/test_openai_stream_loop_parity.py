# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: both streamed entry points must behave identically.

Audit findings 02/R2 and 02/R4.

* **R2** — the ~45-line Chat Completions streaming loop existed verbatim
  in two places (``_stream_text`` and the streaming branch of
  ``generate_and_process_with_tools``), and the copies had already
  drifted apart in which request call they made.  Any fix applied to one
  silently missed the other.  The loop now lives once, and this suite is
  the guard that keeps the two entry points observationally identical.
* **R4** — the usage extractor computed ``text_output_tokens`` and then
  returned ``completion_tokens`` on the non-audio branch, leaving a
  reader unable to tell whether the asymmetry was deliberate.  The two
  branches now agree on what "output tokens" means; these tests pin that
  meaning for both.

No mocks: one real ``ThreadingHTTPServer`` streams the same SSE bytes to
both entry points through the real OpenAI SDK.
"""

from __future__ import annotations

import copy
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from typing import Any

import pytest

from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    StreamRecorder,
    chat_chunk,
    delta_chunk,
)
from kiss.tests.server.pause import Pause

_MODEL = "gpt-parity-under-test"

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo text back",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
        },
    }
]


_delta_chunk = partial(delta_chunk, "chatcmpl-parity", _MODEL)


def _reasoning_and_text_stream(request: Request) -> Reply:
    """Stream reasoning deltas, text deltas and a terminal usage chunk."""
    return Reply(
        sse_chunks=[
            _delta_chunk({"role": "assistant", "reasoning_content": "think"}),
            _delta_chunk({"reasoning_content": "ing"}),
            _delta_chunk({"content": "hello "}),
            _delta_chunk({"content": "world"}, finish_reason="stop"),
            chat_chunk(
                {
                    "id": "chatcmpl-parity",
                    "object": "chat.completion.chunk",
                    "model": _MODEL,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 40,
                        "total_tokens": 140,
                        "prompt_tokens_details": {"cached_tokens": 10},
                    },
                }
            ),
            b"data: [DONE]\n\n",
        ]
    )


def _make_model(base_url: str, printer: StreamRecorder) -> OpenAICompatibleModel:
    """Build a streaming model wired to *printer*.

    Args:
        base_url: The scripted server's ``/v1`` root.
        printer: The transcript collector.

    Returns:
        An initialized model.
    """
    model = OpenAICompatibleModel(
        _MODEL,
        base_url=base_url,
        api_key="test-key",
        token_callback=printer.token,
        thinking_callback=printer.bracket,
    )
    model.initialize("Say hello.")
    return model


class TestStreamingEntryPointsAgree:
    """One loop, so both entry points must produce one behaviour."""

    def test_transcripts_and_usage_match(self) -> None:
        """Same bytes in, same callbacks and same usage out."""
        with ScriptedOpenAIServer(_reasoning_and_text_stream) as server:
            toolless = StreamRecorder()
            model_a = _make_model(server.base_url, toolless)
            content_a, response_a = model_a.generate()

            with_tools = StreamRecorder()
            model_b = _make_model(server.base_url, with_tools)
            _calls, content_b, response_b = (
                model_b.generate_and_process_with_tools(
                    {}, tools_schema=_TOOLS
                )
            )

        assert content_a == content_b == "hello world"
        assert toolless.tokens == with_tools.tokens
        assert toolless.tokens == ["think", "ing", "hello ", "world"]
        assert toolless.thinking == with_tools.thinking == [True, False]
        assert model_a.extract_input_output_token_counts_from_response(
            response_a
        ) == model_b.extract_input_output_token_counts_from_response(response_b)

    def test_both_entry_points_see_the_terminal_usage_chunk(self) -> None:
        """The usage chunk must win over the last content chunk."""
        with ScriptedOpenAIServer(_reasoning_and_text_stream) as server:
            printer = StreamRecorder()
            model = _make_model(server.base_url, printer)
            _content, response = model.generate()
            counts = model.extract_input_output_token_counts_from_response(
                response
            )
        assert counts == (90, 40, 10, 0)


def _split_tool_call_stream(request: Request) -> Reply:
    """Stream a tool call the way providers really send one.

    The first delta carries the id and the name, later deltas carry only
    argument fragments, and one delta carries no function payload at all.
    """
    return Reply(
        sse_chunks=[
            _delta_chunk(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_split",
                            "type": "function",
                            "function": {"name": "echo", "arguments": ""},
                        }
                    ],
                }
            ),
            _delta_chunk(
                {"tool_calls": [{"index": 0, "type": "function"}]}
            ),
            _delta_chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": '{"text": '},
                        }
                    ]
                }
            ),
            _delta_chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": '"hi"}'},
                        }
                    ]
                },
                finish_reason="tool_calls",
            ),
            b"data: [DONE]\n\n",
        ]
    )


def test_tool_call_deltas_are_accumulated_across_chunks() -> None:
    """Id, name and argument fragments arrive in separate chunks."""
    with ScriptedOpenAIServer(_split_tool_call_stream) as server:
        printer = StreamRecorder()
        model = _make_model(server.base_url, printer)
        function_calls, _content, _response = (
            model.generate_and_process_with_tools({}, tools_schema=_TOOLS)
        )
    assert function_calls == [
        {"id": "call_split", "name": "echo", "arguments": {"text": "hi"}}
    ]


def _call_delta(
    arguments: str, call_id: str | None = None, index: int | None = None
) -> dict[str, Any]:
    """Return a ``tool_calls`` delta; *call_id* opens a new call, *index* is sent when given."""
    call: dict[str, Any] = {"function": {"arguments": arguments}}
    if call_id is not None:
        call.update(id=call_id, type="function")
        call["function"]["name"] = "echo"
    if index is not None:
        call["index"] = index
    return {"tool_calls": [call]}


# Two parallel calls whose deltas do not all carry an index.
_ANONYMOUS_DELTA_STREAMS = [
    # A server that omits ``index``: each call's id comes once, on its
    # first delta.  Both calls merged into one slot.
    [
        _call_delta('{"text": "a"}', "call_a"),
        _call_delta("", "call_b"),
        _call_delta('{"text": "b"}'),
    ],
    # A server that omits ``index`` and names the call on every delta:
    # a later fragment joins the slot holding its id.
    [
        _call_delta('{"text":', "call_a"),
        _call_delta("", "call_b"),
        _call_delta(' "a"}', "call_a"),
        _call_delta('{"text": "b"}', "call_b"),
    ],
    # Indexed calls announced out of order: the delta belongs to the call
    # announced last (index 0), not to the one with the greatest index.
    [
        _call_delta("", "call_b", 1),
        _call_delta("", "call_a", 0),
        _call_delta('{"text": "a"}'),
        _call_delta('{"text": "b"}', index=1),
    ],
]


def _tool_call_deltas_stream(deltas: list[dict[str, Any]], request: Request) -> Reply:
    """Stream *deltas* one per chunk, the last one finishing the turn."""
    chunks = [_delta_chunk(delta) for delta in deltas[:-1]]
    chunks.append(_delta_chunk(deltas[-1], finish_reason="tool_calls"))
    return Reply(sse_chunks=[*chunks, b"data: [DONE]\n\n"])


@pytest.mark.parametrize(
    "deltas", _ANONYMOUS_DELTA_STREAMS, ids=["no-index", "repeated-id", "out-of-order"]
)
def test_tool_calls_streamed_without_an_index_stay_separate(deltas: list[dict[str, Any]]) -> None:
    """A delta without ``index`` reaches its own call: one was lost, or got another's arguments."""
    with ScriptedOpenAIServer(partial(_tool_call_deltas_stream, deltas)) as server:
        model = _make_model(server.base_url, StreamRecorder())
        function_calls, _content, _response = (
            model.generate_and_process_with_tools({}, tools_schema=_TOOLS)
        )
    assert function_calls == [
        {"id": "call_a", "name": "echo", "arguments": {"text": "a"}},
        {"id": "call_b", "name": "echo", "arguments": {"text": "b"}},
    ]


_REFUSAL = "I cannot help with that request."


def _refusal_reply(request: Request) -> Reply:
    """Answer with a refusal and null ``content``, streamed when the request streams."""
    if request.body.get("stream"):
        return Reply(
            sse_chunks=[
                _delta_chunk({"role": "assistant", "content": None, "refusal": _REFUSAL[:9]}),
                _delta_chunk({"refusal": _REFUSAL[9:]}, finish_reason="stop"),
                b"data: [DONE]\n\n",
            ]
        )
    message = {"role": "assistant", "content": None, "refusal": _REFUSAL}
    return Reply(
        json_body={
            "id": "chatcmpl-parity",
            "object": "chat.completion",
            "created": 0,
            "model": _MODEL,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 7, "total_tokens": 10},
        }
    )


@pytest.mark.parametrize("with_tools", [False, True], ids=["text", "tools"])
@pytest.mark.parametrize("streamed", [False, True], ids=["non-streamed", "streamed"])
def test_refusal_is_the_text_of_the_turn(streamed: bool, with_tools: bool) -> None:
    """A refusal was dropped by all four paths: the turn read as an empty answer."""
    printer = StreamRecorder()
    with ScriptedOpenAIServer(_refusal_reply) as server:
        model = OpenAICompatibleModel(
            _MODEL,
            base_url=server.base_url,
            api_key="test-key",
            token_callback=printer.token if streamed else None,
        )
        model.initialize("Say hello.")
        if with_tools:
            function_calls, content, _response = (
                model.generate_and_process_with_tools({}, tools_schema=_TOOLS)
            )
            assert function_calls == []
        else:
            content, _response = model.generate()
    assert content == _REFUSAL
    assert "".join(printer.tokens) == (_REFUSAL if streamed else "")
    assert model.conversation[-1] == {"role": "assistant", "content": _REFUSAL}


_ALTERNATIVES_USAGE = {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21}
_EDITED_IN_FLIGHT = {"extra_body": {"n": 2}}


def _edit_as_it_is_sent(model: OpenAICompatibleModel, frame_locals: dict[str, Any]) -> bool:
    """Set ``extra_body`` ``n`` to 1 as *model* sends: a *matching* of :class:`Pause`.

    The hook sees every thread's sends, so another model's leaves *model* untouched.
    """
    if frame_locals.get("self") is model:
        model.model_config["extra_body"]["n"] = 1
    return False


def _choices_chunk(*choices: tuple[int, dict[str, Any], str | None]) -> bytes:
    """Render one chunk holding *choices*, each an ``(index, delta, finish_reason)``."""
    return chat_chunk(
        {
            "id": "chatcmpl-parity",
            "object": "chat.completion.chunk",
            "model": _MODEL,
            "choices": [
                {"index": index, "delta": delta, "finish_reason": finish_reason}
                for index, delta, finish_reason in choices
            ],
        }
    )


def _usage_chunk(usage: dict[str, int]) -> bytes:
    """Render one chunk without choices carrying *usage*."""
    return chat_chunk(
        {
            "id": "chatcmpl-parity",
            "object": "chat.completion.chunk",
            "model": _MODEL,
            "choices": [],
            "usage": usage,
        }
    )


def _two_alternatives_reply(request: Request) -> Reply:
    """Answer a request for two alternatives: "blueberry" calling a, "lemon" calling b.

    Streamed, they come interleaved as a provider sends them: a choice
    per chunk, one chunk holding both in the order ``[1, 0]``, and the
    second alternative cut short (``length``) after the first has ended,
    with a running usage count in between that is not the bill.
    """
    if request.body.get("stream"):
        return Reply(
            sse_chunks=[
                _choices_chunk((0, {"role": "assistant", "content": "blue"}, None)),
                _choices_chunk((1, {"role": "assistant", "content": "lem"}, None)),
                _choices_chunk(
                    (1, _call_delta('{"text": "b"}', "call_b", 0), None),
                    (0, {"content": "berry"}, None),
                ),
                _choices_chunk((0, _call_delta('{"text": "a"}', "call_a", 0), None)),
                _choices_chunk((0, {}, "tool_calls")),
                _usage_chunk({"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}),
                _choices_chunk((1, {"content": "on"}, None)),
                _choices_chunk((1, {}, "length")),
                _usage_chunk(_ALTERNATIVES_USAGE),
                b"data: [DONE]\n\n",
            ]
        )
    alternatives = [("blueberry", "call_a", "a", "tool_calls"), ("lemon", "call_b", "b", "length")]
    return Reply(
        json_body={
            "id": "chatcmpl-parity",
            "object": "chat.completion",
            "created": 0,
            "model": _MODEL,
            "choices": [
                {
                    "index": index,
                    "message": {
                        "role": "assistant",
                        "content": text,
                        **_call_delta(f'{{"text": "{argument}"}}', call_id),
                    },
                    "finish_reason": finish_reason,
                }
                for index, (text, call_id, argument, finish_reason) in enumerate(alternatives)
            ],
            "usage": _ALTERNATIVES_USAGE,
        }
    )


@pytest.mark.parametrize(
    "config",
    [{"n": 2}, {"extra_body": {"n": 2}}, {"n": 1, "extra_body": {"n": 2}}, _EDITED_IN_FLIGHT],
    ids=["n", "extra-body-n", "extra-body-overrides-n", "extra-body-edited-in-flight"],
)
@pytest.mark.parametrize("streamed", [False, True], ids=["non-streamed", "streamed"])
def test_a_request_for_two_alternatives_takes_the_first(
    streamed: bool, config: dict[str, Any]
) -> None:
    """With ``n=2`` the turn is the first alternative, streamed or not.

    The ``n`` sent counts, also when ``extra_body`` (which the SDK merges
    last) names it: the stream read the top-level one only and took
    the running usage before the second alternative ended for the bill.

    The stream took the first choice of every chunk whatever its index:
    the two texts ran into one ("bluelemberryon"), both calls landed in
    one accumulator and the finish reason was the last alternative's.

    The caller's ``extra_body`` edited after the request was built (its
    ``n`` set to 1 as the request is sent) is the next request's: the
    request sent its live mapping while the stream had read ``n=2``.
    """
    printer = StreamRecorder()
    with ScriptedOpenAIServer(_two_alternatives_reply) as server:
        model = OpenAICompatibleModel(
            _MODEL,
            base_url=server.base_url,
            api_key="test-key",
            model_config=copy.deepcopy(config),
            token_callback=printer.token if streamed else None,
        )
        model.initialize("Say hello.")
        in_flight = config is _EDITED_IN_FLIGHT
        sending = (
            OpenAICompatibleModel._stream_request
            if streamed
            else OpenAICompatibleModel._blocking_request
        )
        editing: AbstractContextManager[object] = (
            Pause(sending.__code__, partial(_edit_as_it_is_sent, model))
            if in_flight
            else nullcontext()
        )
        with editing:
            function_calls, content, response = model.generate_and_process_with_tools(
                {}, tools_schema=_TOOLS
            )
    assert model.model_config.get("extra_body") == (
        {"n": 1} if in_flight else config.get("extra_body")
    )
    assert server.requests[0].body["n"] == 2
    assert content == "blueberry"
    assert function_calls == [{"id": "call_a", "name": "echo", "arguments": {"text": "a"}}]
    assert printer.tokens == (["blue", "berry"] if streamed else [])
    assert model.extract_input_output_token_counts_from_response(response)[:2] == (9, 12)


def _usage_reply(usage: dict[str, Any]) -> Any:
    """Build a responder answering with a completion carrying *usage*.

    Args:
        usage: The usage object to return.

    Returns:
        A responder function for the scripted server.
    """

    def responder(request: Request) -> Reply:
        """Answer with a fixed completion and the requested usage."""
        return Reply(
            json_body={
                "id": "chatcmpl-usage",
                "object": "chat.completion",
                "created": 0,
                "model": _MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            }
        )

    return responder


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "prompt_tokens_details": {"cached_tokens": 10},
            },
            (90, 40, 10, 0),
        ),
        (
            {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "prompt_tokens_details": {
                    "cached_tokens": 10,
                    "audio_tokens": 20,
                },
                "completion_tokens_details": {"audio_tokens": 15},
            },
            (70, 25, 10, 0, 0, 20, 15),
        ),
    ],
    ids=["text-only", "with-audio"],
)
def test_output_tokens_mean_the_same_thing_on_both_branches(
    usage: dict[str, Any], expected: tuple[int, ...]
) -> None:
    """Output tokens are always the non-audio completion tokens."""
    with ScriptedOpenAIServer(_usage_reply(usage)) as server:
        model = OpenAICompatibleModel(
            _MODEL, base_url=server.base_url, api_key="test-key"
        )
        model.initialize("Say hi.")
        _content, response = model.generate()
        counts = model.extract_input_output_token_counts_from_response(response)
    assert counts == expected
