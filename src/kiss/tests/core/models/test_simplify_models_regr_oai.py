# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests locking down offline-testable behavior of
``openai_compatible_model.py`` (v1) and ``openai_compatible_model2.py`` (v2)
before/after code simplification.

No mocks, patches, fakes, or monkeypatching: every test calls real
functions and constructs real objects (``types.SimpleNamespace`` instances
are plain Python objects standing in for SDK response payloads; dict-shaped
responses are natively supported by the code under test).  The streaming
tests send real Responses SSE from a loopback server through the SDK; no
other test contacts a network (``base_url="http://localhost:1"`` is never
reached).
"""

from __future__ import annotations

import functools
import json
from types import SimpleNamespace
from typing import Any

from kiss.core.models.openai_compatible_model import (
    OpenAICompatibleModel,
    _anthropic_media_block_to_openai_part,
    _audio_mime_to_format,
    _extract_deepseek_reasoning,
    _provider_model_name,
    _stringify_tool_call_arguments,
    _tool_result_block_text,
)
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2, _hoist
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    responses_event,
)

BASE_URL = "http://localhost:1"


API_KEY = "test"


MODEL = "totally-custom-model-not-in-catalog"


def make_v1(model_name: str = MODEL, **kw: Any) -> OpenAICompatibleModel:
    """Construct a v1 model pointing at an unreachable endpoint."""
    return OpenAICompatibleModel(model_name, BASE_URL, API_KEY, **kw)


def make_v2(model_name: str = MODEL, **kw: Any) -> OpenAICompatibleModel2:
    """Construct a v2 model pointing at an unreachable endpoint."""
    return OpenAICompatibleModel2(model_name, BASE_URL, API_KEY, **kw)


def _fc(call_id: str, name: str = "f") -> dict[str, Any]:
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": "{}"}


def _fco(call_id: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": "ok"}


def _dict_response(output: list[dict[str, Any]], status: str = "completed") -> dict[str, Any]:
    return {"status": status, "output": output}


def _completed(output: list[dict[str, Any]]) -> bytes:
    """Render the terminal ``response.completed`` SSE event for *output*."""
    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": MODEL,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        **_dict_response(output),
    }
    return responses_event("response.completed", {"response": response})


def _sse_reply(sse_chunks: list[bytes], _request: Request) -> Reply:
    """Answer every request with the Responses SSE stream *sse_chunks*."""
    return Reply(sse_chunks=sse_chunks)


def _serve(*sse_chunks: bytes) -> ScriptedOpenAIServer:
    """Start a loopback Responses endpoint that streams *sse_chunks*."""
    return ScriptedOpenAIServer(functools.partial(_sse_reply, list(sse_chunks)))


def _text_delta(output_index: int, delta: str) -> bytes:
    """Render one ``response.output_text.delta`` SSE event."""
    return responses_event(
        "response.output_text.delta",
        {
            "item_id": f"msg_{output_index}",
            "output_index": output_index,
            "content_index": 0,
            "delta": delta,
            "logprobs": [],
        },
    )


def test_provider_model_name() -> None:
    assert _provider_model_name("openrouter/foo/bar") == "foo/bar"
    assert _provider_model_name("gpt-5.5-xhigh") == "gpt-5.5"
    assert _provider_model_name("openrouter/openai/gpt-5.5-xhigh") == "openai/gpt-5.5"
    assert _provider_model_name("plain-model") == "plain-model"


def test_audio_mime_to_format() -> None:
    assert _audio_mime_to_format("audio/mpeg") == "mp3"
    assert _audio_mime_to_format("audio/x-wav") == "wav"
    assert _audio_mime_to_format("audio/unknown-sub") == "unknown-sub"
    assert _audio_mime_to_format("noslash") == "noslash"


def test_extract_deepseek_reasoning() -> None:
    assert _extract_deepseek_reasoning("<think> why </think> ans") == "ans"
    assert _extract_deepseek_reasoning("no tags here") == "no tags here"


def test_anthropic_media_block_to_openai_part() -> None:
    img = _anthropic_media_block_to_openai_part(
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "AAA"},
        }
    )
    assert img == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAA"},
    }
    doc = _anthropic_media_block_to_openai_part(
        {"type": "document", "source": {"type": "url", "url": "http://x/y.pdf"}}
    )
    assert doc == {"type": "file", "file": {"file_data": "http://x/y.pdf"}}
    assert _anthropic_media_block_to_openai_part({"type": "image", "source": {}}) is None


def test_stringify_tool_call_arguments() -> None:
    out = _stringify_tool_call_arguments(
        [
            {"id": "1", "function": {"name": "f", "arguments": {"a": 1}}},
            {"id": "2", "function": {"name": "g", "arguments": '{"b":2}'}},
            "passthrough",
        ]
    )
    assert json.loads(out[0]["function"]["arguments"]) == {"a": 1}
    assert out[1]["function"]["arguments"] == '{"b":2}'
    assert out[2] == "passthrough"
    none_args = _stringify_tool_call_arguments([{"function": {"name": "h", "arguments": None}}])
    assert none_args[0]["function"]["arguments"] == "{}"


def test_tool_result_block_text() -> None:
    assert _tool_result_block_text({"content": "plain"}) == "plain"
    assert (
        _tool_result_block_text(
            {
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "image", "source": {}},
                    {"type": "text", "text": "b"},
                ]
            }
        )
        == "ab"
    )
    assert _tool_result_block_text({"content": None}) == ""
    assert _tool_result_block_text({"content": 42}) == "42"


def test_normalize_message_for_api_plain_and_whitespace() -> None:
    n = OpenAICompatibleModel._normalize_message_for_api
    assert n({"role": "user", "content": "hi"}) == [{"role": "user", "content": "hi"}]
    assert n({"role": "user", "content": "   "}) == []
    kept = n({"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    ]})
    assert len(kept) == 1 and kept[0]["tool_calls"]


def test_normalize_message_for_api_anthropic_tool_use() -> None:
    msgs = OpenAICompatibleModel._normalize_message_for_api(
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "using tool"},
                {"type": "thinking", "thinking": "secret"},
                {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}},
            ],
        }
    )
    assert len(msgs) == 1
    msg = msgs[0]
    assert msg["role"] == "assistant"
    assert msg["content"] == "using tool"
    assert msg["tool_calls"][0]["id"] == "t1"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"a": 1}


def test_normalize_message_for_api_anthropic_tool_result() -> None:
    msgs = OpenAICompatibleModel._normalize_message_for_api(
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
        }
    )
    assert msgs == [{"role": "tool", "tool_call_id": "t1", "content": "ok"}]


def test_build_tool_call_lists_and_accum() -> None:
    fcs, raws = OpenAICompatibleModel._build_tool_call_lists(
        [("id1", "f", '{"a": 1}'), ("id2", "g", "not json")]
    )
    assert fcs == [
        {"id": "id1", "name": "f", "arguments": {"a": 1}},
        {"id": "id2", "name": "g", "arguments": {}},
    ]
    assert raws[1]["function"]["arguments"] == "not json"
    fcs2, _ = OpenAICompatibleModel._parse_tool_call_accum(
        {
            1: {"id": "b", "name": "g", "arguments": "{}"},
            0: {"id": "a", "name": "f", "arguments": "{}"},
        }
    )
    assert [fc["id"] for fc in fcs2] == ["a", "b"]


def test_v1_extract_token_counts() -> None:
    m = make_v1()
    resp = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=10,
            prompt_tokens_details=SimpleNamespace(cached_tokens=20, cache_write_tokens=5),
        )
    )
    assert m.extract_input_output_token_counts_from_response(resp) == (75, 10, 20, 5)
    assert m.extract_input_output_token_counts_from_response(
        SimpleNamespace(usage=None)
    ) == (0, 0, 0, 0)


def test_v1_cache_control_openrouter_anthropic() -> None:
    m = make_v1("openrouter/anthropic/claude-fake")
    kwargs: dict[str, Any] = {}
    m._apply_cache_control_for_openrouter_anthropic(kwargs)
    assert kwargs["extra_body"]["cache_control"] == {"type": "ephemeral"}

    m2 = make_v1(
        "openrouter/anthropic/claude-fake", model_config={"enable_cache": False}
    )
    kwargs2: dict[str, Any] = {}
    m2._apply_cache_control_for_openrouter_anthropic(kwargs2)
    assert kwargs2 == {}

    m3 = make_v1()
    kwargs3: dict[str, Any] = {}
    m3._apply_cache_control_for_openrouter_anthropic(kwargs3)
    assert kwargs3 == {}


def test_chat_parts_to_responses_parts() -> None:
    parts = OpenAICompatibleModel._chat_parts_to_responses_parts(
        [
            {"type": "text", "text": "hello"},
            {"type": "text", "text": "   "},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
            {"type": "file", "file": {"file_data": "data:application/pdf;base64,BB"}},
            {"type": "input_audio", "input_audio": {"data": "CC", "format": "mp3"}},
            {"type": "bogus"},
        ]
    )
    assert parts == [
        {"type": "input_text", "text": "hello"},
        {"type": "input_image", "image_url": "data:image/png;base64,AA", "detail": "auto"},
        {
            "type": "input_file",
            "filename": "attachment.pdf",
            "file_data": "data:application/pdf;base64,BB",
        },
        {"type": "input_audio", "input_audio": {"data": "CC", "format": "mp3"}},
    ]


def test_chat_message_to_responses_items() -> None:
    conv = OpenAICompatibleModel._chat_message_to_responses_items
    assert conv({"role": "tool", "tool_call_id": "c1", "content": "res"}) == [
        {"type": "function_call_output", "call_id": "c1", "output": "res"}
    ]
    items = conv(
        {
            "role": "assistant",
            "content": "text",
            "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}}
            ],
        }
    )
    assert items[0] == {"role": "assistant", "content": "text"}
    assert items[1]["type"] == "function_call"
    assert items[1]["call_id"] == "c2"
    assert json.loads(items[1]["arguments"]) == {"a": 1}
    assert conv({"role": "user", "content": "hi"}) == [{"role": "user", "content": "hi"}]
    assert conv({"role": "user", "content": "  "}) == []


def test_hoist_flattens_tools_tool_choice_and_response_format() -> None:
    assert _hoist(
        {
            "type": "function",
            "function": {"name": "f", "description": "d", "parameters": {}, "strict": True},
        },
        "function",
    ) == {
        "type": "function",
        "name": "f",
        "description": "d",
        "parameters": {},
        "strict": True,
    }
    already_flat = {"type": "function", "name": "already-flat", "parameters": {}}
    assert _hoist(already_flat, "function") is already_flat
    assert _hoist({"type": "function", "function": {"name": "f"}}, "function") == {
        "type": "function",
        "name": "f",
    }
    assert _hoist("auto", "function") == "auto"
    assert _hoist(
        {"type": "json_schema", "json_schema": {"name": "s", "schema": {}}}, "json_schema"
    ) == {"type": "json_schema", "name": "s", "schema": {}}
    assert _hoist({"type": "json_object"}, "json_schema") == {"type": "json_object"}


def test_normalize_input() -> None:
    norm = OpenAICompatibleModel2._normalize_input(
        [
            {"type": "_kiss_pending_tool_result_attachment", "data": "x"},
            {"type": "message", "content": [{"type": "output_text", "text": "hi"}]},
            {"role": "user", "content": "   "},
            {"role": "user", "content": [{"type": "input_text", "text": " "}]},
            {"role": "user", "content": [{"type": "refusal", "refusal": ""}]},
            {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
            {"role": "assistant", "content": None},
            "not-a-dict",
        ]
    )
    assert norm == [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hi"}],
        },
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
        "not-a-dict",
    ]


def test_is_valid_json() -> None:
    v = OpenAICompatibleModel2._is_valid_json
    assert not v("")
    assert not v("{")
    assert v('{"a": 1}')


def test_reasoning_inner_index() -> None:
    r = OpenAICompatibleModel2._reasoning_inner_index
    assert r(SimpleNamespace(summary_index=0), ) == 0
    assert r(SimpleNamespace(summary_index=3)) == 3
    assert r(SimpleNamespace(summary_index=None, content_index=2)) == 2
    assert r(SimpleNamespace()) == 0
    assert r(SimpleNamespace(summary_index="bogus")) == 0
    assert r(SimpleNamespace(summary_index=None, content_index="bogus")) == 0


def test_add_function_results_uses_pending_call_id() -> None:
    m = make_v2()
    m.initialize("hi")
    m.conversation.append(_fc("c1"))
    m._pending_function_calls = [{"name": "f", "call_id": "c1"}]
    m.add_function_results_to_conversation_and_return([("f", {"result": "ok"})])
    assert m.conversation[-1] == _fco("c1")
    assert m._pending_function_calls == []


def test_add_function_results_fallback_unanswered() -> None:
    m = make_v2()
    m.initialize("hi")
    m.conversation.append(_fc("c9", "g"))
    m._pending_function_calls = []
    m.add_function_results_to_conversation_and_return([("g", {"result": "r"})])
    assert m.conversation[-1] == {
        "type": "function_call_output",
        "call_id": "c9",
        "output": "r",
    }


def test_parse_non_streaming_dict_response() -> None:
    resp = _dict_response(
        [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "hello"},
                    {"type": "refusal", "refusal": "no"},
                ],
            },
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "f",
                "arguments": "{}",
                "id": "i1",
            },
            {"type": "function_call", "call_id": "c2", "name": "g", "id": "i2"},
            {"type": "function_call", "call_id": "c3", "name": "h", "id": "i3", "arguments": None},
            {"type": "function_call", "call_id": "c4", "name": "k", "id": "i4", "arguments": ""},
        ]
    )
    content, tcs = OpenAICompatibleModel2._parse_non_streaming(resp)
    assert content == "hellono"
    # No (or null) arguments stay absent, so a streamed call keeps its own.
    assert tcs == [
        {"id": "c1", "name": "f", "arguments": "{}", "item_id": "i1", "output_index": "1"},
        {"id": "c2", "name": "g", "item_id": "i2", "output_index": "2"},
        {"id": "c3", "name": "h", "item_id": "i3", "output_index": "3"},
        {"id": "c4", "name": "k", "arguments": "", "item_id": "i4", "output_index": "4"},
    ]


def test_build_function_calls() -> None:
    out = OpenAICompatibleModel2._build_function_calls(
        [
            {"id": "c1", "name": "f", "arguments": '{"a": 1}'},
            {"id": "c2", "name": "g", "arguments": "broken"},
        ]
    )
    assert out == [
        {"id": "c1", "name": "f", "arguments": {"a": 1}},
        {"id": "c2", "name": "g", "arguments": {}},
    ]


def test_v2_extract_token_counts_dict_usage() -> None:
    m = make_v2()
    resp = {
        "usage": {
            "input_tokens": 100,
            "output_tokens": 7,
            "input_tokens_details": {"cached_tokens": 30},
        }
    }
    assert m.extract_input_output_token_counts_from_response(resp) == (70, 7, 30, 0, 0)
    assert m.extract_input_output_token_counts_from_response({}) == (0, 0, 0, 0, 0)


def test_consume_stream_text_deltas() -> None:
    tokens: list[str] = []
    message = {"type": "message", "content": [{"type": "output_text", "text": "Hello"}]}
    with _serve(_text_delta(0, "Hel"), _text_delta(0, "lo"), _completed([message])) as server:
        m = OpenAICompatibleModel2(MODEL, server.base_url, API_KEY, token_callback=tokens.append)
        m.initialize("hi")
        content, response = m.generate()
    assert content == "Hello"
    assert tokens == ["Hel", "lo"]
    assert response.status == "completed"


def test_consume_stream_done_only_text() -> None:
    tokens: list[str] = []
    done = responses_event(
        "response.output_text.done",
        {
            "item_id": "msg_0",
            "output_index": 0,
            "content_index": 0,
            "text": "Hi",
            "logprobs": [],
        },
    )
    with _serve(done, _completed([])) as server:
        m = OpenAICompatibleModel2(MODEL, server.base_url, API_KEY, token_callback=tokens.append)
        m.initialize("hi")
        content, _response = m.generate()
    assert content == "Hi"
    assert tokens == ["Hi"]


def test_consume_stream_reasoning_brackets() -> None:
    tokens: list[str] = []
    thinking: list[bool] = []
    summary_delta = responses_event(
        "response.reasoning_summary_text.delta",
        {"item_id": "rs_0", "output_index": 0, "summary_index": 0, "delta": "mull"},
    )
    message = {"type": "message", "content": [{"type": "output_text", "text": "ans"}]}
    with _serve(summary_delta, _text_delta(1, "ans"), _completed([message])) as server:
        m = OpenAICompatibleModel2(
            MODEL,
            server.base_url,
            API_KEY,
            token_callback=tokens.append,
            thinking_callback=thinking.append,
        )
        m.initialize("hi")
        content, _response = m.generate()
    assert content == "ans"
    assert tokens == ["mull", "ans"]
    assert thinking == [True, False]


def _f(a: int) -> str:
    """Tool of the function-call stream test.

    Args:
        a: A number.
    """
    return str(a)


def test_consume_stream_function_call() -> None:
    tokens: list[str] = []
    fc_final = {
        "type": "function_call",
        "call_id": "c1",
        "name": "_f",
        "arguments": '{"a": 1}',
        "id": "i1",
        "status": "completed",
    }
    added_item = {**fc_final, "arguments": "", "status": "in_progress"}
    arguments = {"item_id": "i1", "output_index": 0}
    events = [
        responses_event("response.output_item.added", {"output_index": 0, "item": added_item}),
        responses_event(
            "response.function_call_arguments.delta", {**arguments, "delta": '{"a"'}
        ),
        responses_event(
            "response.function_call_arguments.delta", {**arguments, "delta": ": 1}"}
        ),
        responses_event(
            "response.function_call_arguments.done", {**arguments, "arguments": '{"a": 1}'}
        ),
        _completed([fc_final]),
    ]
    with _serve(*events) as server:
        m = OpenAICompatibleModel2(MODEL, server.base_url, API_KEY, token_callback=tokens.append)
        m.initialize("hi")
        function_calls, content, _response = m.generate_and_process_with_tools({"_f": _f})
    assert content == ""
    assert [(c["id"], c["name"], c["arguments"]) for c in function_calls] == [
        ("c1", "_f", {"a": 1})
    ]


def test_v1_initialize_with_system_instruction() -> None:
    m = make_v1(model_config={"system_instruction": "be nice"})
    m.initialize("hello")
    assert m.conversation == [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "hello"},
    ]


def test_v1_add_function_results() -> None:
    m = make_v1()
    m.initialize("hello")
    m.conversation.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "cid", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        }
    )
    m.add_function_results_to_conversation_and_return([("f", {"result": "done"})])
    assert m.conversation[-1] == {
        "role": "tool",
        "tool_call_id": "cid",
        "content": "done",
    }


def test_v2_initialize_conversation_shape() -> None:
    m = make_v2()
    m.initialize("hello")
    assert m.conversation == [
        {"role": "user", "content": [{"type": "input_text", "text": "hello"}]}
    ]
