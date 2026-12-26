# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Responses delegate's lifecycle.

Audit findings 02/I1, 02/I5, 02/R3 and 02/I4.  ``OpenAICompatibleModel``
(Chat Completions) routes tool-bearing reasoning turns through a cached
``OpenAICompatibleModel2`` delegate, and that cache leaked state in four
distinct ways:

* **I1** — the delegate captured ``token_callback`` / ``thinking_callback``
  by value when it was constructed and nothing ever refreshed them.
  ``KISSAgent._reset`` reuses a model across sub-sessions and rebinds the
  *model's* callbacks to the new run's printer, so run 2's delegated
  turns streamed every token and thinking bracket into run 1's dead
  printer — while run 2's own non-delegated turns streamed correctly.
* **I5** — ``delegate.initialize("_")`` ran before every delegated step,
  and ``initialize`` builds a brand-new ``OpenAI`` client.  A 100-step
  agentic run built 100 clients and 100 httpx connection pools, so every
  step paid a fresh handshake instead of reusing a keep-alive connection.
* **R3** — ``_delegate_raw_items`` grew by one whole-turn payload per tool
  call and was never evicted, not even by ``reset_conversation()``.
* **I4** — ``OpenAICompatibleModel2`` cleared its per-turn state only in
  ``initialize()``, so ``reset_conversation()`` left
  ``_pending_function_calls`` behind and the next generation was rejected
  on a fresh, empty conversation — a permanently unusable model object.

No mocks: a real ``ThreadingHTTPServer`` speaks the Responses API to the
real OpenAI SDK, and the client's connection reuse is measured from the
server side by counting distinct TCP peers.
"""

from __future__ import annotations

import json
import threading
from functools import partial
from typing import Any

import pytest

from kiss.core import stop_signal
from kiss.core.context_compaction import apply_compaction, plan_compaction
from kiss.core.models.model_info import (
    custom_model_config,
    delete_custom_model,
    model,
    save_custom_model,
)
from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    StreamRecorder,
    responses_event,
)
from kiss.tests.server.pause import Pause, on_thread

_MODEL = "gpt-delegate-under-test"
_REASONING_TEXT = "weighing the options"
_TEXT = "calling the tool"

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


def echo(text: str) -> str:
    """Echo back ``text`` (test-only tool stub).

    Args:
        text: The string to echo.

    Returns:
        The input string unchanged.
    """
    return text


def _output_items(call_id: str) -> list[dict[str, Any]]:
    """Return the ``response.output`` items of one tool-bearing turn.

    Args:
        call_id: The ``call_id`` of the emitted function call.

    Returns:
        A reasoning item, an assistant message and a function call.
    """
    return [
        {
            "type": "reasoning",
            "id": f"rs_{call_id}",
            "summary": [{"type": "summary_text", "text": _REASONING_TEXT}],
        },
        {
            "type": "message",
            "id": f"msg_{call_id}",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": _TEXT, "annotations": []}],
        },
        {
            "type": "function_call",
            "id": f"fc_{call_id}",
            "call_id": call_id,
            "name": "echo",
            "arguments": '{"text": "hi"}',
        },
    ]


def _completed_response(call_id: str) -> dict[str, Any]:
    """Return a completed Responses payload carrying one tool call.

    Args:
        call_id: The ``call_id`` of the emitted function call.

    Returns:
        The response object.
    """
    return {
        "id": f"resp_{call_id}",
        "object": "response",
        "created_at": 0,
        "model": _MODEL,
        "status": "completed",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": _output_items(call_id),
        "usage": {
            "input_tokens": 5,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 4,
            "output_tokens_details": {"reasoning_tokens": 3},
            "total_tokens": 9,
        },
    }


def _stream_chunks(call_id: str) -> list[bytes]:
    """Render the SSE events of one streamed tool-bearing turn.

    Args:
        call_id: The ``call_id`` of the emitted function call.

    Returns:
        The SSE chunks, ending with ``response.completed``.
    """
    return [
        responses_event(
            "response.created",
            {"response": {"id": f"resp_{call_id}", "status": "in_progress",
                          "output": []}},
        ),
        responses_event(
            "response.reasoning_summary_text.delta",
            {
                "item_id": f"rs_{call_id}",
                "output_index": 0,
                "summary_index": 0,
                "delta": _REASONING_TEXT,
            },
        ),
        responses_event(
            "response.output_text.delta",
            {
                "item_id": f"msg_{call_id}",
                "output_index": 1,
                "content_index": 0,
                "delta": _TEXT,
            },
        ),
        responses_event(
            "response.output_item.added",
            {
                "output_index": 2,
                "item": {
                    "type": "function_call",
                    "id": f"fc_{call_id}",
                    "call_id": call_id,
                    "name": "echo",
                    "arguments": "",
                },
            },
        ),
        responses_event(
            "response.function_call_arguments.delta",
            {
                "item_id": f"fc_{call_id}",
                "output_index": 2,
                "delta": '{"text": "hi"}',
            },
        ),
        responses_event(
            "response.completed", {"response": _completed_response(call_id)}
        ),
    ]


class _ToolTurnPolicy:
    """Answers every ``/v1/responses`` call with one fresh tool call."""

    def __init__(self) -> None:
        """Start the call-id counter."""
        self.turns = 0
        self.lock = threading.Lock()

    def __call__(self, request: Request) -> Reply:
        """Return a streamed or JSON tool-call turn, matching the request."""
        with self.lock:
            self.turns += 1
            call_id = f"call_{self.turns}"
        if request.body.get("stream"):
            return Reply(sse_chunks=_stream_chunks(call_id))
        return Reply(json_body=_completed_response(call_id))


def _make_chat_model(
    base_url: str,
    token_callback: Any = None,
    thinking_callback: Any = None,
) -> OpenAICompatibleModel:
    """Build a v1 model that delegates tool turns to the Responses API.

    Args:
        base_url: The scripted server's ``/v1`` root.
        token_callback: Optional streamed-token callback.
        thinking_callback: Optional thinking-bracket callback.

    Returns:
        An initialized model.
    """
    model = OpenAICompatibleModel(
        _MODEL,
        base_url=base_url,
        api_key="test-key",
        model_config={"reasoning_effort": "high", "use_responses_api": True},
        token_callback=token_callback,
        thinking_callback=thinking_callback,
    )
    model.initialize("Do the thing.")
    return model


def _run_tool_turn(model: OpenAICompatibleModel) -> None:
    """Run one delegated tool turn and answer its tool call.

    Args:
        model: The model under test.
    """
    model.generate_and_process_with_tools({"echo": echo}, tools_schema=_TOOLS)
    model.add_function_results_to_conversation_and_return(
        [("echo", {"result": "hi"})]
    )


class TestDelegateCallbacksFollowTheModel:
    """I1: the cached delegate must stream to the *current* printer."""

    def test_second_run_streams_to_the_new_printer(self) -> None:
        """Rebinding the model's callbacks must reach the delegate."""
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            first = StreamRecorder()
            model = _make_chat_model(
                server.base_url, first.token, first.bracket
            )
            _run_tool_turn(model)
            assert _REASONING_TEXT in "".join(first.tokens)
            first_transcript = list(first.tokens)

            # Exactly what KISSAgent._reset does when the same model
            # instance is reused for the next task.
            second = StreamRecorder()
            model.token_callback = second.token
            model.thinking_callback = second.bracket
            model.reset_conversation()
            model.initialize("Do the next thing.")
            _run_tool_turn(model)

        assert _REASONING_TEXT in "".join(second.tokens), (
            "the new run's printer received nothing: the delegate is still "
            "streaming into the previous run's printer"
        )
        assert _TEXT in "".join(second.tokens)
        assert second.thinking == [True, False]
        assert first.tokens == first_transcript, (
            "a finished task's printer received the next run's tokens"
        )


class TestDelegateFollowsTheStallTimeout:
    """The delegate streams under its owner's current stall tolerance."""

    def test_stall_timeout_is_resynced_every_turn(self) -> None:
        """A changed owner tolerance reaches the cached delegate."""
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            model = _make_chat_model(server.base_url)
            _run_tool_turn(model)
            delegate = model._responses_delegate
            assert delegate is not None
            assert delegate._stream_stall_timeout == model._stream_stall_timeout
            model._stream_stall_timeout = 7.5
            _run_tool_turn(model)
        assert delegate._stream_stall_timeout == 7.5


class TestDelegateReusesItsConnection:
    """I5: the delegate must not rebuild its client on every step."""

    def test_five_turns_share_a_connection(self) -> None:
        """Five delegated steps must not open five connections."""
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            model = _make_chat_model(server.base_url)
            for _ in range(5):
                _run_tool_turn(model)
            connections = server.connection_keys
            requests = len(server.requests)
        assert requests == 5
        assert len(connections) <= 2, (
            f"{len(connections)} connections for {requests} delegated steps — "
            f"a new OpenAI client (and pool) is being built per step"
        )


class TestDelegateRawItemsAreBounded:
    """R3: the per-call_id item cache must not grow without bound."""

    def test_cache_tracks_only_live_tool_calls(self) -> None:
        """Entries survive only while their call_id is in the conversation."""
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            model = _make_chat_model(server.base_url)
            for _ in range(4):
                _run_tool_turn(model)
                live = {
                    tc["id"]
                    for msg in model.conversation
                    for tc in (msg.get("tool_calls") or [])
                }
                assert set(model._delegate_raw_items) == live

            model.reset_conversation()
            assert model._delegate_raw_items == {}

    def test_trimmed_tool_call_is_evicted(self) -> None:
        """Context trimming must take the cached items with it.

        Sorcar drops older messages to stay inside the context window;
        the raw items cached for a call_id that is no longer anywhere in
        the conversation can never be replayed again.
        """
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            model = _make_chat_model(server.base_url)
            _run_tool_turn(model)
            _run_tool_turn(model)
            assert set(model._delegate_raw_items) == {"call_1", "call_2"}

            model.conversation = [
                msg
                for msg in model.conversation
                if "call_1" not in str(msg)
            ]
            _run_tool_turn(model)
        assert set(model._delegate_raw_items) == {"call_2", "call_3"}

    def test_cache_is_emptied_for_a_discarded_conversation(self) -> None:
        """A reset conversation must not keep paying for its old turns."""
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            model = _make_chat_model(server.base_url)
            _run_tool_turn(model)
            assert model._delegate_raw_items
            model.reset_conversation()
            model.initialize("Fresh start.")
            _run_tool_turn(model)
            assert len(model._delegate_raw_items) == 1

    def test_initialize_alone_empties_the_cache(self) -> None:
        """``initialize()`` starts a new conversation: the old turns' items go.

        A model reused across sessions is re-initialised, not reset, and
        the next session may never take the delegated path that prunes
        the cache, so the previous session's payloads would otherwise
        stay for the model's lifetime.
        """
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            model = _make_chat_model(server.base_url)
            _run_tool_turn(model)
            assert model._delegate_raw_items
            model.initialize("Fresh start.")
        assert model._delegate_raw_items == {}


class TestResponsesModelResetsTurnState:
    """I4: ``reset_conversation()`` must clear per-turn Responses state."""

    def _make(self, base_url: str, streaming: bool) -> OpenAICompatibleModel2:
        """Build a direct Responses model.

        Args:
            base_url: The scripted server's ``/v1`` root.
            streaming: Attach a token callback to take the stream path.

        Returns:
            An initialized model.
        """
        model = OpenAICompatibleModel2(
            _MODEL,
            base_url=base_url,
            api_key="test-key",
            token_callback=(lambda _t: None) if streaming else None,
        )
        model.initialize("Do the thing.")
        return model

    def test_reset_allows_a_fresh_generation(self) -> None:
        """A stopped tool turn must not brick the model object."""
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            model = self._make(server.base_url, streaming=False)
            model.generate_and_process_with_tools(
                {"echo": echo}, tools_schema=_TOOLS
            )
            assert model._pending_function_calls

            # The user pressed Stop before the results were delivered, and
            # the agent reused the model via reset_conversation().
            model.reset_conversation()
            model.conversation = [
                {"role": "user", "content": [{"type": "input_text", "text": "hi"}]}
            ]
            content, _response = model.generate()
        assert content == _TEXT

    def test_non_streamed_turn_after_a_streamed_one(self) -> None:
        """A non-streamed turn records its items in the response's own order.

        The ordering a streamed turn reveals travels with that turn's
        result and nothing of it is left on the model, so the next turn,
        streamed or not, lays out its message and function_call items
        exactly as its terminal response lists them.
        """
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            model = self._make(server.base_url, streaming=True)
            model.generate_and_process_with_tools(
                {"echo": echo}, tools_schema=_TOOLS
            )
            streamed_tail = [item.get("type") for item in model.conversation[-2:]]
            model.add_function_results_to_conversation_and_return(
                [("echo", {"result": "hi"})]
            )
            model.token_callback = None
            _calls, content, _response = model.generate_and_process_with_tools(
                {"echo": echo}, tools_schema=_TOOLS
            )
        assert content == _TEXT
        assert streamed_tail == ["message", "function_call"]
        assert [item.get("type") for item in model.conversation[-2:]] == streamed_tail


class TestDelegateStateSurvivesReuse:
    """The delegate must stay usable across a reset of its owner."""

    def test_owner_reset_leaves_the_delegate_usable(self) -> None:
        """A reset owner's next delegated turn must not trip on the delegate's leftovers.

        The delegate still holds the previous turn's pending function
        calls after the owner's reset (the owner does not reset it: every
        delegated turn starts from a clean delegate anyway), and the next
        turn must go through on the same, kept delegate.
        """
        with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
            model = _make_chat_model(server.base_url)
            model.generate_and_process_with_tools(
                {"echo": echo}, tools_schema=_TOOLS
            )
            delegate = model._responses_delegate
            assert delegate is not None
            assert delegate._pending_function_calls

            model.reset_conversation()
            assert delegate._pending_function_calls

            model.initialize("Fresh start.")
            _run_tool_turn(model)
            assert model._responses_delegate is delegate
            assert delegate._pending_function_calls


def _tool_turn_with_a_big_first_argument(request: Request) -> Reply:
    """Answer every request with one tool call, the first carrying a 30,000-character argument."""
    answered = sum(item.get("type") == "function_call_output" for item in request.body["input"])
    response = _completed_response(f"call_{answered + 1}")
    if not answered:
        response["output"][-1]["arguments"] = json.dumps({"text": "x" * 30_000})
    return Reply(json_body=response)


def test_a_compacted_argument_is_the_one_the_delegate_replays() -> None:
    """An argument that context compaction stubbed is replayed as the stub.

    The delegated turn's raw Responses items were replayed as cached,
    so the edit of the Chat conversation never reached the wire: every
    later request carried (and the account paid for) the 30,000
    characters reported dropped.  The turn's other items and the turn
    nothing edited are still replayed as the provider sent them.
    """
    with ScriptedOpenAIServer(_tool_turn_with_a_big_first_argument) as server:
        model = _make_chat_model(server.base_url)
        _run_tool_turn(model)
        _run_tool_turn(model)
        # The second result is not old: no model turn has seen it yet.
        plan = plan_compaction(model.conversation, keep_recent=0)
        assert [(edit.kind, edit.dropped > 29_000) for edit in plan] == [("argument", True)]
        apply_compaction(plan)
        assert model.drop_stale_reasoning() == 0  # an OpenAI model's reasoning is not signed
        _run_tool_turn(model)
    replayed = [item for item in server.requests[-1].body["input"] if "type" in item]
    first_call, second_call = (item for item in replayed if item["type"] == "function_call")
    stub = plan[0].holder["arguments"]
    assert first_call == {**_output_items("call_1")[-1], "arguments": stub}
    assert second_call == _output_items("call_2")[-1]
    assert [item["id"] for item in replayed if item["type"] == "reasoning"] == [
        "rs_call_1",
        "rs_call_2",
    ]


def _signed_tool_turn(request: Request) -> Reply:
    """As :func:`_tool_turn_with_a_big_first_argument`, by a model that signs its reasoning."""
    reply = _tool_turn_with_a_big_first_argument(request)
    assert reply.json_body is not None
    reply.json_body["output"][0]["format"] = "anthropic-claude-v1"
    return reply


@pytest.mark.parametrize("rejected", [False, True])
def test_signed_reasoning_of_delegated_turns_goes_with_an_edit(rejected: bool) -> None:
    """Round 2 (C6-R3): reasoning signed over an edited message is not replayed.

    A delegated turn's reasoning is in the cache of raw items, not in
    the Chat conversation, so the invalidation that follows an edit
    found none (it returned 0, rejected or not) and the next request
    carried both signed items after the stubbed argument: what the
    provider rejects.  They go now; the calls and messages stay.
    """
    with ScriptedOpenAIServer(_signed_tool_turn) as server:
        model = _make_chat_model(server.base_url)
        _run_tool_turn(model)
        _run_tool_turn(model)
        apply_compaction(plan_compaction(model.conversation, keep_recent=0))
        assert model.drop_stale_reasoning(rejected) == 2
        _run_tool_turn(model)
    replayed = [item for item in server.requests[-1].body["input"] if "type" in item]
    assert [item["id"] for item in replayed if item["type"] != "function_call_output"] == [
        "msg_call_1", "fc_call_1", "msg_call_2", "fc_call_2",
    ]


def _tool_turn_or_embedding(request: Request) -> Reply:
    """Answer an embeddings request with one vector, any other with a tool call."""
    if request.path.endswith("/embeddings"):
        vector = {"object": "embedding", "index": 0, "embedding": [0.5]}
        return Reply(json_body={"object": "list", "model": _MODEL, "data": [vector]})
    return Reply(json_body=_completed_response("call_1"))


def test_a_built_model_keeps_its_id_for_delegated_turns_and_embeddings() -> None:
    """Round 2 (C6-R1): a model sends the id it was built with on every path.

    The Responses delegate and the embeddings call resolved the name
    again when they were first used.  A custom ``-xhigh`` id deleted
    after the model was built was then sent to the model's endpoint as
    the alias's base, another model, at this one's prices.
    """
    name = "fx21-review-xhigh"
    with ScriptedOpenAIServer(_tool_turn_or_embedding) as server:
        assert save_custom_model(name, server.base_url) is None
        try:
            built = model(name, model_config=custom_model_config(name))
        finally:
            assert delete_custom_model(name) is None
        assert isinstance(built, OpenAICompatibleModel)
        built.model_config.update(use_responses_api=True, reasoning_effort="high")
        built.initialize("Do the thing.")
        _run_tool_turn(built)
        built.get_embedding("x")
    assert [(request.path, request.body["model"]) for request in server.requests] == [
        ("/v1/responses", name),
        ("/v1/embeddings", name),
    ]


@pytest.mark.parametrize("streaming", [False, True])
def test_delegated_turn_returns_the_tool_call(streaming: bool) -> None:
    """Both transports must still parse the delegated tool call."""
    printer = StreamRecorder()
    with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
        model = _make_chat_model(
            server.base_url,
            printer.token if streaming else None,
            printer.bracket if streaming else None,
        )
        function_calls, content, _response = (
            model.generate_and_process_with_tools(
                {"echo": echo}, tools_schema=_TOOLS
            )
        )
    assert content == _TEXT
    assert function_calls == [
        {"id": "call_1", "name": "echo", "arguments": {"text": "hi"}}
    ]
    assert model.take_partial_usage_response() is None, "a returned response is billed again"


def _tool_turn_into(
    model: OpenAICompatibleModel, stop: threading.Event, errors: list[BaseException]
) -> None:
    """Thread body: one delegated tool turn of *model* under *stop*, what it raised in *errors*."""
    stop_signal.set_thread_stop_event(stop)
    try:
        model.generate_and_process_with_tools({"echo": echo}, tools_schema=_TOOLS)
    except BaseException as error:  # noqa: BLE001 - the error is the result
        errors.append(error)
    finally:
        stop_signal.set_thread_stop_event(None)


def test_a_forced_stop_after_the_delegate_returned_still_bills_its_response() -> None:
    """A forced Stop while the owner files the delegated turn loses no usage (audit C8/F2).

    The delegate gives its record of the response up as it returns, and
    the owner kept none: the runner's ``KeyboardInterrupt`` landing in the
    owner's own processing left the agent nothing to bill.  The turn is
    held as it appends the assistant message.
    """
    filing_code = OpenAICompatibleModel._append_assistant_turn.__code__
    errors: list[BaseException] = []
    stop = threading.Event()
    with ScriptedOpenAIServer(_ToolTurnPolicy()) as server:
        model = _make_chat_model(server.base_url)
        turn = threading.Thread(target=_tool_turn_into, args=(model, stop, errors), daemon=True)
        try:
            with Pause(filing_code, partial(on_thread, turn)) as filing:
                turn.start()
                assert filing.paused.wait(10), "the delegated turn never came back"
                assert inject_async_exception(turn.ident or -1, KeyboardInterrupt) == 1  # a Stop
        except BaseException:
            stop.set()  # the turn may be in a request the Pause's release does not end
            raise
        finally:
            if turn.ident is not None:
                turn.join(10)
    assert not turn.is_alive(), "the stopped turn never returned"
    assert errors and isinstance(errors[0], KeyboardInterrupt), f"the Stop was ignored: {errors}"
    billed = model.take_partial_usage_response()
    assert billed is not None, "the delegated response was lost to the bill"
    assert model.extract_input_output_token_counts_from_response(billed)[:2] == (5, 4)
    assert model.take_partial_usage_response() is None, "the response is billed twice"
