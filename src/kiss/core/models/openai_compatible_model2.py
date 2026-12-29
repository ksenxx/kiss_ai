# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""OpenAI-compatible model targeting the **Responses API** (``/v1/responses``).

This is a sibling of :class:`OpenAICompatibleModel` (Chat Completions).
The Responses API natively supports the combination of ``tools`` and
``reasoning.effort`` — including the ``"xhigh"`` level used by the gpt-5.5
family — that ``/v1/chat/completions`` rejects for GPT-5.x/o-series
reasoning models.  The v2 model exists so the agentic loop can keep
sending tools without having to strip ``reasoning_effort``.

The public surface mirrors v1 (``initialize``, ``generate``,
``generate_and_process_with_tools``,
``add_function_results_to_conversation_and_return``,
``extract_input_output_token_counts_from_response``, ``get_embedding``)
so callers can swap implementations without changing call sites.
"""

import base64
import contextlib
import copy
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, NamedTuple

from openai.resources.responses import Responses
from openai.types.responses import response_create_params
from pydantic import BaseModel

from kiss.core import stop_signal, user_context
from kiss.core.kiss_error import KISSError
from kiss.core.models.model import (
    Attachment,
    ThinkingCallback,
    TokenCallback,
    _get_attr_or_key,
    accepted_request_params,
    checked_nonempty,
    split_system_cache_break,
    strip_system_cache_break,
)
from kiss.core.models.openai_compatible_model import (
    OpenAICompatibleBase,
    OpenAICompatibleModel,
    _await_call,
    _conversation_with_tools_prompt,
    _extract_deepseek_reasoning,
    _function_call_entry,
    _function_call_item,
    _streamed_slot,
    _terminal_error,
)
from kiss.core.models.stream_abort import shutdown_pool_sockets
from kiss.core.prompt_cache_keepalive import PingFailedError

logger = logging.getLogger(__name__)


class _StreamOrder(NamedTuple):
    """The output ordering one streamed turn revealed.

    Attributes:
        item_indexes: Output item id to its ``output_index``.
        message_index: The ``output_index`` of the first text-bearing
            message, ``None`` when the turn streamed no text.
    """

    item_indexes: dict[str, int]
    message_index: int | None


def _new_tool_slot() -> dict[str, str]:
    """Return an empty streamed function-call accumulator slot."""
    return {"id": "", "name": "", "arguments": "", "item_id": ""}


def _content_index(event: Any) -> int:
    """Return the content-part index of a text stream *event* (``0`` when absent)."""
    return int(getattr(event, "content_index", 0) or 0)


_PART_TEXT_FIELD = {"input_text": "text", "output_text": "text", "refusal": "refusal"}


def _part_is_blank(part: dict[str, Any]) -> bool:
    """Return whether a text-bearing Responses content *part* holds only whitespace.

    Only ``input_text``, ``output_text`` and ``refusal`` parts can be
    blank; every other part type (images, files) is never blank.
    """
    ptype = part.get("type")
    field = _PART_TEXT_FIELD.get(ptype) if isinstance(ptype, str) else None
    return field is not None and not str(part.get(field, "")).strip()


def _move_markers(args_from_delta: set[int], args_from_added: set[int], src: int, dst: int) -> None:
    """Re-key the argument-source markers of the slot moved from *src* to *dst*.

    Markers already at *dst* stay, so a slot merged into an occupant keeps
    the markers of both.

    Args:
        args_from_delta: Indices whose arguments came from deltas.
        args_from_added: Indices whose arguments came from ``added``.
        src: The index the slot left.
        dst: The index it now holds.
    """
    for markers in (args_from_delta, args_from_added):
        if src in markers:
            markers.discard(src)
            markers.add(dst)


def _hoist(value: Any, nested_key: str) -> Any:
    """Hoist a Chat-Completions ``{"type": nested_key, nested_key: {...}}`` dict flat.

    Chat Completions nests the payload of a function tool
    (``{"type":"function","function":{"name":...}}``), of a ``tool_choice``
    target and of a ``json_schema`` response format one level deeper than
    the Responses API, which wants the same fields on the top level
    (``{"type":"function","name":...}``).

    Args:
        value: A tool, ``tool_choice`` or ``response_format`` value in
            either shape.
        nested_key: The ``type`` the nested shape carries, which is also
            the key holding the nested dict.

    Returns:
        A new flat dict when *value* has the nested shape; otherwise
        *value* itself (a string such as ``"auto"``, a dict of another
        type, or one that is already flat).
    """
    if (
        isinstance(value, dict)
        and value.get("type") == nested_key
        and isinstance(value.get(nested_key), dict)
    ):
        flat = {k: v for k, v in value.items() if k != nested_key}
        flat.update(value[nested_key])
        flat["type"] = nested_key
        return flat
    return value


def _terminal_response_error(
    status: str, reason: str, message: str, detail: str, code: str | int | None, text: str = ""
) -> KISSError:
    """Return the error for a terminal ``failed`` / ``incomplete`` response.

    Args:
        status: ``"failed"`` or ``"incomplete"``.
        reason: The ``incomplete_details.reason`` of an incomplete
            response (``""`` when absent).
        message: What ended and how, in the adapter's words.
        detail: What the provider reported of it, which the error's text
            ends with: its error message, else *reason* (``""`` when it
            gave neither).
        code: The provider's error code (``None`` when it gave none),
            attached to the error for ``getattr(error, "code", None)``: a
            ``server_error`` is endpoint trouble, not a refused request,
            and the message does not say which.
        text: The text the response held when it ended; the typed errors
            carry it.

    Returns:
        :class:`ContentFilterError` when the content filter stopped the
        response, :class:`OutputCapError` when it hit ``max_output_tokens``
        (both make the agentic loop fail over to another model family
        instead of retrying the same one), else a plain :class:`KISSError`.
        Only an ``incomplete`` response is typed by its reason.  An error
        that quotes the provider is marked
        (:func:`kiss.core.user_context.quoting_provider`); a typed one
        whose *detail* is the reason it is typed by is not, both reasons
        being words of this adapter.
    """
    reason = reason if status == "incomplete" else ""
    error = _terminal_error(
        reason, "max_output_tokens", f"{message}: {detail}" if detail else message, text
    )
    # ``KISSError`` declares no ``code``, hence ``setattr`` and the ``getattr`` of its readers.
    setattr(error, "code", code)
    if detail and (type(error) is KISSError or detail != reason):
        user_context.quoting_provider(error)
    return error


def _pending_index(calls: list[dict[str, str]], func_name: str, call_id: str) -> int | None:
    """Return the index of the pending call one tool result answers.

    Args:
        calls: The pending (or unanswered) ``{"name", "call_id"}`` entries.
        func_name: The name of the function whose result is being added.
        call_id: The result's explicit ``tool_use_id`` (``""`` when none).

    Returns:
        The entry carrying *call_id* when the result names one (an id no
        entry carries answers nothing: matching it by name would consume
        another call and record the result under an id the conversation
        does not hold), else the first entry named *func_name*, else
        ``None``.
    """
    for j, pending in enumerate(calls):
        matched = pending.get("call_id") == call_id if call_id else pending.get("name") == func_name
        if matched:
            return j
    return None


# The request parameters a Responses call accepts, taken from the SDK's own
# signature (keyword-only, no **kwargs), and the sub-keys its
# ``stream_options`` declares (the Chat Completions shape differs).
# ``background`` is left out: such a request is answered with a queued job,
# and this transport returns the answer of its one request, it polls for none.
_RESPONSES_REQUEST_PARAMS = accepted_request_params(Responses.create) - {"background"}
_RESPONSES_STREAM_OPTION_KEYS = frozenset(response_create_params.StreamOptions.__annotations__)

# The statuses of a reply that carries no answer yet, or never will.
_UNFINISHED_STATUSES = ("queued", "in_progress", "cancelled")


# ``gpt-<version>`` at the start of the name, after a route prefix or after
# the vendor segment of a Bedrock id (``bedrock/us.openai.gpt-6-astra``).
_GPT_VERSION = re.compile(r"(?:^|[/.])gpt-(\d+)(?:\.(\d+))?")


def supports_reasoning_context(model_name: str) -> bool:
    """Return whether *model_name* takes the Responses ``reasoning.context`` field.

    OpenAI's GPT-5.6 family and later (``gpt-5.6-*``, ``gpt-6-*``, with or
    without a route prefix, and their Amazon Bedrock ids) render the
    reasoning of earlier turns by default and accept ``current_turn`` to
    stop; earlier GPT models and other vendors reject or ignore the field.

    Args:
        model_name: The model name as the catalog spells it.
    """
    from kiss.core.models.model_families import family_of

    if family_of(model_name) != "openai":
        return False
    version = _GPT_VERSION.search(model_name.strip().lower())
    if version is None:
        return False
    return (int(version.group(1)), int(version.group(2) or 0)) >= (5, 6)


# Lever ``prefix``: how many shared parts of a system prompt get an explicit
# cache breakpoint of their own in the leading message (the framework's
# prompt, the user's standing instructions).  A request may carry four
# breakpoints, and the conversation takes up to two of them
# (:meth:`OpenAICompatibleModel2._system_prompt_message`).
_MAX_SHARED_PROMPT_BLOCKS = 2


def _system_prompt_blocks(
    system_instruction: str, cache_breakpoint: dict[str, str]
) -> list[dict[str, Any]]:
    """Return the ``input_text`` blocks that carry *system_instruction* in a leading message.

    Each shared part of the instruction
    (:func:`~kiss.core.models.model.split_system_cache_break`: the text in
    front of a marker, the whole instruction when it has none) ends in
    *cache_breakpoint*, so the request up to it is one cache entry that
    every request with the same prefix reads; the shared parts after the
    first travel as one block (:data:`_MAX_SHARED_PROMPT_BLOCKS`).  The
    per-run tail after the last marker follows unmarked, unless it is blank.

    Args:
        system_instruction: The configured instruction, markers included.
        cache_breakpoint: The ``prompt_cache_breakpoint`` of a shared block.

    Returns:
        The blocks; none when the instruction holds no text.
    """
    shared, tail = split_system_cache_break(system_instruction, _MAX_SHARED_PROMPT_BLOCKS)
    blocks: list[dict[str, Any]] = [
        {"type": "input_text", "text": part, "prompt_cache_breakpoint": dict(cache_breakpoint)}
        for part in shared
    ]
    if tail.strip():
        blocks.append({"type": "input_text", "text": tail})
    return blocks


def _with_breakpoint(item: Any) -> dict[str, Any] | None:
    """Return a copy of *item* whose last text ends in an explicit cache breakpoint.

    Args:
        item: One item of a normalized ``input`` array.

    Returns:
        The copy for a tool result with text and for a user message with
        text; ``None`` for every other item (an image alone, a blank tool
        result, a reply of the model), which can carry no breakpoint.
    """
    if not isinstance(item, dict):
        return None
    mark = {"prompt_cache_breakpoint": {"mode": "explicit"}}
    if item.get("type") == "function_call_output":
        output = item.get("output")
        if isinstance(output, str) and output.strip():
            return {**item, "output": [{"type": "input_text", "text": output, **mark}]}
        return None
    if item.get("role") != "user":
        return None
    content = item.get("content")
    if isinstance(content, str):
        return {**item, "content": [{"type": "input_text", "text": content, **mark}]}
    parts: list[Any] = list(content or ())
    for position in range(len(parts) - 1, -1, -1):
        part = parts[position]
        if isinstance(part, dict) and part.get("type") == "input_text":
            parts[position] = {**part, **mark}
            return {**item, "content": parts}
    return None


def _with_conversation_breakpoint(items: list[Any]) -> list[Any]:
    """Return *items* with an explicit cache breakpoint on the text that ends the conversation.

    A Claude request through OpenRouter whose system prompt carries
    explicit breakpoints needs one on the conversation too: the top-level
    ``cache_control`` alone moves a breakpoint along the conversation on
    four of OpenRouter's five upstreams, but Amazon Bedrock ignores it
    next to explicit ones, and every request then pays the whole
    conversation at the input price (measured on 2026-12-06 with
    ``claude-haiku-5.5``, third request of a task: 7,217 of 15,510 tokens
    uncached there, 2 with this breakpoint on each of the five;
    ``evidence/B/claude_providers_haiku55_*.out`` and
    ``evidence/B/route_matrix_claude_haiku55_fixed_*.out``; the
    ``evidence/`` files this module names are in
    ``reports/2026-12-06-prompt-cache-levers/evidence.tar.gz``).

    The last item that can carry one gets it (:func:`_with_breakpoint`);
    the stored conversation is not touched.

    Args:
        items: The normalized ``input`` array, without the leading message.

    Returns:
        The array to send; *items* itself when no item can carry a breakpoint.
    """
    for index in range(len(items) - 1, -1, -1):
        marked = _with_breakpoint(items[index])
        if marked is not None:
            return [*items[:index], marked, *items[index + 1 :]]
    return items


# Lever ``pings``: a keep-alive ping is given up after this many seconds
# (the Anthropic adapter's bound), and asks for this much output: OpenRouter
# answers a cap of 1 with an ``incomplete`` reply of one output token
# (``evidence/B/ping_quick_openrouter_claude_haiku55.out``), whatever a
# ``max_tokens`` the caller passed through beside it says
# (``evidence/OB/live_max_tokens.out``).
_PING_TIMEOUT_SECONDS = 30.0
_PING_MAX_OUTPUT_TOKENS = 1
# The events a Responses stream ends with; each carries the response and its usage.
_PING_TERMINAL_EVENTS = frozenset({"response.completed", "response.incomplete", "response.failed"})


def _ping_streamed(create: Callable[..., Any], **kwargs: Any) -> Any:
    """Send a keep-alive ping as a streamed request and return the event its stream ends with.

    The ping of a step that was streamed: OpenRouter keeps the thinking of
    a Claude conversation's earlier turns only in a request sent the way
    their replies came, so the same request sent unstreamed is a shorter
    prompt, which reads the cache up to the first turn that thought and
    writes the rest again.  Measured on 2026-12-19, the third step of a
    conversation sent again under a cap of 1: streamed, ``claude-opus-5.5``
    read 22,842 of 22,844 tokens and wrote none, ``claude-fable-5.2`` read
    22,751 of 22,753; unstreamed, the first read 22,596 and wrote 122 and
    the second read none and wrote 22,721
    (``evidence/p1/stream_claude-opus-5.5-max_adf9868d9fb8.json``,
    ``evidence/p1/stream_claude-fable-5.2-max_639c348a41f7.json``).  A
    conversation whose steps were not streamed is the mirror image: its
    unstreamed ping read all 22,930 tokens and a streamed one 22,593
    (``evidence/p1/stream_claude-opus-5.5-max_44f5683d84c4.json``).  In the
    14 days before, 2,884 of the 3,045 pings of Claude models through
    OpenRouter, all unstreamed after streamed steps, wrote the conversation
    again (``evidence/p1/history_baseline.txt``).

    Args:
        create: The SDK call that opens the stream (``client.responses.create``).
        **kwargs: Its keyword arguments, without ``stream``.

    Returns:
        The event that ends the stream.  Its ``response`` has the ping's
        usage, and its ``type`` says whether that response failed, which
        the response's own ``status``, an optional field, need not.

    Raises:
        KISSError: The stream ended without such an event, or with a bare
            ``error`` event, which carries the error itself and no response;
            the peer may keep the stream open after it.
    """
    with create(stream=True, **kwargs) as events:
        for event in events:
            kind = getattr(event, "type", "")
            if kind == "error":
                detail = OpenAICompatibleModel2._failure_detail(event)
                raise KISSError(f"The stream of a keep-alive ping ended with an error: {detail}")
            if kind in _PING_TERMINAL_EVENTS:
                return event
    raise KISSError("The stream of a keep-alive ping ended without a response.")


# ``claude-<tier>-<major>[.<minor>]``, or ``claude-<major>.<minor>-<tier>``
# as the 3.x ids spell it.
_CLAUDE_VERSION = re.compile(r"claude-(?:[a-z]+-)?(\d+)(?:\.(\d+))?")


def _as_sent(value: Any) -> Any:
    """Return a part of a request as the SDK sends it: one of its models as its set fields."""
    return value.model_dump(exclude_unset=True) if isinstance(value, BaseModel) else value


def _output_cap_sets_thinking_budget(model_name: str, reasoning: Any) -> bool:
    """Return whether a Claude request's thinking budget follows ``max_output_tokens``.

    Claude before 4.6 thinks within a token budget, which OpenRouter
    derives from the reasoning effort and the output cap; the prompt cache
    is keyed on that budget, so a request re-sent with a smaller cap reads
    the tools and the system prompt only and writes the conversation again.
    Measured on 2026-12-06 with ``claude-haiku-4.5``, tokens read and
    written by the request re-sent under a cap of 1: 7,289 and 3,412 with
    ``reasoning`` ``{"effort": "low"}``, 7,148 and 3,352 with ``{"enabled":
    true}``; everything read and nothing written with effort ``none``
    (10,701), with ``{"enabled": false}`` alone or beside an effort (11,304,
    10,701), with a ``summary`` alone (10,500) and with a budget of the
    caller's own, ``{"max_tokens": 2000}`` (10,925)
    (``evidence/OB/live_old_claude_reasoning_haiku45.out`` and
    ``..._b.out``).  Claude 4.6 and later think adaptively and read the
    same entries under any cap (``claude-sonnet-4.6`` read 10,702 and wrote
    nothing, ``evidence/B/ping_cap1_claude_sonnet46.out``), and so are the
    ``-latest`` aliases treated, which name no version.

    Args:
        model_name: The model name as the catalog spells it.
        reasoning: The ``reasoning`` field of the request as it was sent:
            a mapping, or the SDK's model of one.

    Returns:
        ``True`` for a Claude model before 4.6 whose request turns reasoning
        on (an effort other than ``none``, or ``enabled``) and not off again.
    """
    version = _CLAUDE_VERSION.search(model_name)
    if version is None or (int(version.group(1)), int(version.group(2) or 0)) >= (4, 6):
        return False
    reasoning = _as_sent(reasoning)
    if not isinstance(reasoning, Mapping) or reasoning.get("enabled") is False:
        return False
    return reasoning.get("enabled") is True or reasoning.get("effort") not in (None, "none")


def _carries_cache_breakpoint(items: list[Any]) -> bool:
    """Return whether a content part of *items* carries a ``prompt_cache_breakpoint``.

    The adapter stores none in the conversation, so such a part is the
    caller's own: he places the breakpoints of his requests himself.

    Args:
        items: A normalized ``input`` array; an item and a part may be a
            mapping or one of the SDK's models.
    """
    for item in map(_as_sent, items):
        parts = item.get("content") if isinstance(item, Mapping) else None
        if isinstance(parts, (list, tuple)) and any(
            isinstance(part, Mapping) and "prompt_cache_breakpoint" in part
            for part in map(_as_sent, parts)
        ):
            return True
    return False


def _carries_system_text(item: Any, text: str) -> bool:
    """Return whether *item* is a ``role="system"`` input item whose text is *text*.

    Args:
        item: One item of a normalized ``input`` array.
        text: The configured system instruction (cache marker stripped).

    Returns:
        ``True`` when the item's string content, or the joined ``text`` of
        its parts, equals *text* once any cache-break marker is removed.
    """
    if not isinstance(item, dict) or item.get("role") != "system":
        return False
    content = item.get("content")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return isinstance(content, str) and strip_system_cache_break(content) == text


def _is_system_prompt(item: Any, text: str) -> bool:
    """Return whether *item* is a ``role="system"`` input item that holds *text* and nothing else.

    Args:
        item: One item of a normalized ``input`` array.
        text: The configured system instruction (cache marker stripped).

    Returns:
        ``True`` when the item carries *text* (:func:`_carries_system_text`)
        in a string or in ``input_text`` parts only: an item that also
        holds an image or a file is more than the prompt.
    """
    if not _carries_system_text(item, text):
        return False
    content = item["content"]
    return isinstance(content, str) or all(
        isinstance(part, dict) and part.get("type") == "input_text" for part in content
    )


class OpenAICompatibleModel2(OpenAICompatibleBase):
    """OpenAI-compatible model that targets the Responses API.

    The only behavioural difference vs :class:`OpenAICompatibleModel` is the
    transport: every text generation goes through ``/v1/responses`` and the
    parameters are reshaped accordingly (``reasoning.effort`` instead of
    ``reasoning_effort``, flat tool schemas, ``instructions`` instead of a
    ``system`` message, ``input_text``/``input_image``/``input_file``
    content parts, ``function_call_output`` items for tool results).  Where
    the provider honours explicit prompt-cache breakpoints the system
    prompt travels in a leading message instead of ``instructions``
    (:meth:`_system_prompt_message`).
    """

    _TEXT_PART_TYPE = "input_text"

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str,
        model_config: dict[str, Any] | None = None,
        token_callback: TokenCallback | None = None,
        thinking_callback: ThinkingCallback | None = None,
        registered: dict[str, Any] | None = None,
    ):
        """Initialize a Responses-API-targeting OpenAI-compatible model.

        Args:
            model_name: The model id (optionally prefixed by ``openrouter/``).
            base_url: API endpoint root, e.g. ``https://api.openai.com/v1``.
            api_key: Bearer token for the endpoint.
            model_config: Optional model parameters.  Recognised keys
                mirror v1: ``reasoning_effort``, ``system_instruction``,
                ``extra_headers``, ``enable_cache``, plus any other key
                forwarded to ``responses.create(...)``.
            token_callback: Called with each streamed text token.
            thinking_callback: Called with ``True`` when a reasoning block
                starts and ``False`` when it ends.
            registered: The registry as the ``model`` factory read it (see
                :class:`OpenAICompatibleBase`); read when needed, if omitted.
        """
        super().__init__(
            model_name,
            base_url,
            api_key,
            model_config=model_config,
            token_callback=token_callback,
            thinking_callback=thinking_callback,
            registered=registered,
        )
        self._pending_function_calls: list[dict[str, str]] = []
        # The request sent last, kept where a keep-alive ping may re-send it
        # (keep_prompt_cache_warm): a copy of its kwargs, the client it
        # went through and whether it was streamed; None once a ping showed
        # that the cache no longer holds it.
        self._last_request: tuple[dict[str, Any], Any, bool] | None = None
        # The client of the keep-alive pings, built with ``self.client``
        # (_ensure_client); None where no ping is sent.
        self._ping_client: Any = None

    def _ensure_client(self) -> None:
        """Build the SDK client as the base class does and, where pings are sent, theirs with it.

        A keep-alive ping needs a connection pool of its own: giving a
        ping up shuts down every socket of its pool, which must not cut a
        request a tool has open on the adapter's.  The SDK and httpx read
        the proxies, the organization, the project and more headers from
        the environment whenever a client is built, and a client has no
        public way to hand them on (``evidence/OB/httpx_client_attrs.out``).
        So the pings' client is built here, by the adapter's own builder
        and right after the adapter's client: nothing about a ping's route
        or headers is read when it is sent, however the environment has
        changed by then.
        """
        client = self.client
        super()._ensure_client()
        if self.client is client:
            return
        if self._ping_client is not None:
            self._ping_client.close()
        self._ping_client = (
            self._build_client().with_options(max_retries=0)
            if self._pings_prompt_cache()
            else None
        )

    def keeps_reasoning_turns(self) -> bool:
        """Return whether the requests render the current turn's reasoning only.

        True for the models that take ``reasoning.context``
        (:func:`supports_reasoning_context`) when ``Config.reasoning_keep_turns``
        is positive and the caller set no ``reasoning.context`` of its own.
        """
        from kiss.core.config import DEFAULT_CONFIG

        reasoning_cfg = self.model_config.get("reasoning")
        if isinstance(reasoning_cfg, dict) and "context" in reasoning_cfg:
            return False
        return DEFAULT_CONFIG.reasoning_keep_turns > 0 and supports_reasoning_context(
            self.model_name
        )

    def initialize(self, prompt: str, attachments: list[Attachment] | None = None) -> None:
        """Initialize the conversation with ``prompt`` and any ``attachments``.

        The ``system_instruction`` (if any) is captured separately and
        forwarded to the Responses API via the top-level ``instructions``
        argument, or in a leading message built for each request
        (:meth:`_system_prompt_message`) — it is never stored in the
        conversation.

        Args:
            prompt: The initial user prompt.
            attachments: Optional list of image / PDF / audio attachments
                to attach to the initial user message.
        """
        self._ensure_client()
        self.conversation = []
        self._pending_function_calls = []
        parts = self._attachments_to_content_parts(attachments) if attachments else []
        parts.append(self._text_part(prompt))
        self.conversation.append({"role": "user", "content": parts})

    def reset_conversation(self) -> None:
        """Reset the conversation together with the pending tool calls.

        The base implementation clears only the conversation.  Leaving
        ``_pending_function_calls`` behind would then reject the next
        generation on a *fresh, empty* conversation — a permanently
        unusable model object.
        """
        super().reset_conversation()
        self._pending_function_calls = []

    def _request_response(
        self, kwargs: dict[str, Any]
    ) -> tuple[str, list[dict[str, str]], Any, _StreamOrder]:
        """Issue one Responses request, streaming iff a token callback is set.

        The single place a turn talks to ``responses.create``; a keep-alive
        ping sends the same request again (:meth:`keep_prompt_cache_warm`),
        from a copy taken here, kept with the client the request goes
        through and with whether it is streamed: the conversation the
        kwargs share their items with is edited and grows while the tool
        calls run.

        Args:
            kwargs: The request kwargs; ``stream`` is set here when
                streaming.

        Returns:
            ``(content, tool_calls, response, order)``; ``order`` is empty
            for a non-streamed turn, whose items carry no output indexes.
        """
        self._last_request = None
        if self._pings_prompt_cache():
            # A value of the caller's that cannot be copied (a read-only
            # mapping) raises here: the request is sent as ever, and not pinged.
            with contextlib.suppress(Exception):
                self._last_request = (
                    copy.deepcopy(kwargs),
                    self.client,
                    self.token_callback is not None,
                )
        if self.token_callback is not None:
            return self._stream_request(self.client.responses.create, kwargs, self._consume_stream)
        # Billed already (see _consume_stream): a failed status, a parse
        # error or the caller's tool-call validation raising from here on
        # must leave the usage for the agent's partial-usage drain, so
        # _blocking_request records it in _rejected_response.
        response = self._blocking_request(self.client.responses.create, kwargs)
        self._raise_for_failed_response(response)
        # A stream says so itself: it ends without ``response.completed``.
        status = _get_attr_or_key(response, "status")
        if status in _UNFINISHED_STATUSES:
            raise KISSError(f"Responses API returned {status} response")
        content, tool_calls = self._parse_non_streaming(response)
        return content, tool_calls, response, _StreamOrder({}, None)

    def _pings_prompt_cache(self) -> bool:
        """Return whether a keep-alive ping may re-send this adapter's requests.

        With lever ``pings`` (``Config.cache_gateway_pings``), on a row of
        the route table that pings (:attr:`CacheRoute.pings`: a Claude model
        through OpenRouter, its cache on).
        """
        from kiss.core.config import DEFAULT_CONFIG

        # The lever first: with it off, nothing of the request is looked at.
        if not DEFAULT_CONFIG.cache_gateway_pings:
            return False
        route = self._cache_route()
        return route is not None and route.pings

    def keep_prompt_cache_warm(
        self,
        function_map: dict[str, Callable[..., Any]],
        tools_schema: list[dict[str, Any]] | None = None,
    ) -> Any | None:
        """Send the last request again so that the cache entries it left live five more minutes.

        With lever ``pings`` (``Config.cache_gateway_pings``), for a Claude
        model through OpenRouter: its cache entries live five minutes, and
        a tool call that outlasts them makes the next request write the
        whole conversation again.  Measured on 2026-12-06 with
        ``claude-haiku-5.5``: 330 seconds after a request the next one read
        nothing and wrote 13,292 tokens; with a ping at 240 seconds it read
        12,424 and wrote 121 (``evidence/B/ping_240_330_arm_control.out``,
        ``evidence/B/ping_240_330_arm_ping.out``).  The ping is the request
        the last step sent, with its prompt, tools, reasoning and
        ``cache_control``, streamed if the step was
        (:func:`_ping_streamed`), so it reads the very entries the next
        request looks for and writes nothing; the conversation, which by
        now ends with the reply whose tool calls are running, is not read.
        Its output is capped at :data:`_PING_MAX_OUTPUT_TOKENS`, whatever cap
        the step's ``extra_body`` named, except where the thinking budget
        of the request as it was sent follows the cap
        (:func:`_output_cap_sets_thinking_budget`): there the request goes
        as it was and the reply is generated again (``claude-haiku-4.5``
        read all 10,724 tokens so;
        ``evidence/B/ping_old_claude_haiku45_fixed.out``).

        The ping goes through a client of its own, built together with
        the one the request went through (:meth:`_ensure_client`): giving
        a ping up shuts down every socket of its pool, which must not cut
        a request a tool has open on the adapter's, and nothing about its
        route or its headers is read from the environment at this point,
        so a conversation and a key leave as the requests of the task do.
        A ping given up takes that client with it: no further ping is
        sent until the adapter builds its clients again.

        A ping that wrote to the cache or read nothing from it kept
        nothing warm (the entry had expired, or another upstream served
        the request): the pings of this tool call end there, since each
        further one could write the conversation once more.

        No other family of this transport gets pings: GPT-5.6 and later
        keep an entry for 30 minutes, and the others bill no cache write
        for the requests this adapter sends
        (``evidence/B/families_summary.txt``).

        Args:
            function_map: The agent's tools; unused, the last request
                carries them.
            tools_schema: The pre-built tool schema list; unused likewise.

        Returns:
            The raw response of the ping, for cost accounting, or ``None``
            when there is nothing to keep warm or no way to send it: the
            lever is off, the requests are on no row of the route table
            that pings, no request was sent yet, a ping found the cache
            cold, the client the request went through is no longer the
            adapter's (it was replaced, or a request given up took it
            down), the pings have no client (none is built while the
            lever is off, and a ping given up took the last one down), or
            the model may no longer send a request
            (:meth:`Model._access_refusal`): the next request of the task
            says why.

        Raises:
            TimeoutError: No reply within :data:`_PING_TIMEOUT_SECONDS`, or
                the task was stopped meanwhile.  The request went down
                with the pool it was sent through, which is the ping's own:
                a connection still being set up fails there and is closed
                when it arrives, so nothing is sent once this is raised.
            PingFailedError: The reply reports a failure of its own (the
                status ``failed``, an ``error``, or a stream that ends with
                ``response.failed``).  What it says it read is billed, so
                the error carries the reply.
            KISSError: The stream of a streamed ping ended without a
                response, or with an ``error`` event.
            Exception: What the SDK raised for a ping the gateway refused.
        """
        last_request, ping_client = self._last_request, self._ping_client
        if last_request is None or ping_client is None or not self._pings_prompt_cache():
            return None
        request, client, streamed = last_request
        if client is not self.client or self._access_refusal():
            return None
        # ``stream`` is the SDK's to set.  ``stream_options`` belong to a
        # stream: a streamed ping keeps the step's (they are no part of the
        # cap), an unstreamed one sends none, as OpenAI answers them without
        # ``stream`` with HTTP 400 (_blocking_request drops the step's too).
        dropped = ("stream",) if streamed else ("stream", "stream_options")
        # The SDK merges the extra body into the request last: what it names
        # is what was sent, and a cap set beside it would be replaced.
        extra_body = {
            key: value
            for key, value in (request.get("extra_body") or {}).items()
            if key not in dropped
        }
        reasoning = {**request, **extra_body}.get("reasoning")
        if not _output_cap_sets_thinking_budget(self.model_name, reasoning):
            extra_body["max_output_tokens"] = _PING_MAX_OUTPUT_TOKENS
        kwargs = {**request, "timeout": _PING_TIMEOUT_SECONDS, "extra_body": extra_body}
        for key in dropped:
            kwargs.pop(key, None)
        create = ping_client.responses.create
        # No SDK retries: a failed ping is just a cold cache, and the agent
        # thread waits for this request when the tool call ends.  The SDK
        # timeout bounds the silence between bytes only, so the request as
        # a whole, a stream to its last event, gets the same deadline and
        # is torn down at once when the task is stopped (the keep-alive
        # thread carries its stop event).  The teardown is of the httpx
        # client, whose pools it aborts (the SDK's client holds none): a
        # connection still being set up fails the request there, so a ping
        # given up is not sent when its address lookup returns at last.
        outcome: dict[str, Any] = {}
        deadline = time.monotonic() + _PING_TIMEOUT_SECONDS
        _await_call(
            outcome,
            partial(_ping_streamed, create) if streamed else create,
            kwargs,
            deadline,
            partial(shutdown_pool_sockets, ping_client._client),
            "openai-keepalive-ping",
        )
        if "response" not in outcome:
            # A request given up holds the connection error of its own teardown.
            if stop_signal.stop_requested() or time.monotonic() >= deadline:
                self._ping_client = None
                ping_client.close()
                raise TimeoutError(
                    f"keep-alive ping given up after {_PING_TIMEOUT_SECONDS:.0f}s "
                    "or at the task's stop"
                )
            raise outcome["error"]
        reply = outcome["response"]
        # A streamed ping's reply is the event its stream ended with
        # (_ping_streamed): ``response.failed`` says that the response
        # failed, which the response itself need not say again.
        response = reply.response if streamed else reply
        if (
            (streamed and reply.type == "response.failed")
            or _get_attr_or_key(response, "status") == "failed"
            or _get_attr_or_key(response, "error")
        ):
            detail = self._failure_detail(response) or "no error given"
            raise PingFailedError(f"keep-alive ping answered as failed: {detail}", response)
        _, _, cache_read, *cache_writes = self.extract_input_output_token_counts_from_response(
            response
        )
        if not cache_read or any(cache_writes):
            self._last_request = None
        return response

    @staticmethod
    def _attachment_to_content_part(att: Attachment) -> dict[str, Any] | None:
        """Convert a single :class:`Attachment` to a Responses-API content part.

        Args:
            att: The attachment to convert.

        The accepted formats are exactly the Chat Completions transport's
        (:meth:`OpenAICompatibleModel._attachment_to_content_part`, which
        logs the warning for a rejected one); its part is then mapped to
        the Responses shape by the same converter the delegated tool
        turns use, so both transports carry an attachment identically.

        Returns:
            A Responses-API content part dict (``input_image`` /
            ``input_file`` / ``input_audio``) or ``None`` if OpenAI does
            not accept the MIME type (e.g. video).
        """
        chat_part = OpenAICompatibleModel._attachment_to_content_part(att)
        if chat_part is None:
            return None
        return OpenAICompatibleModel._chat_parts_to_responses_parts([chat_part])[0]

    def _consume_pending_call_id(
        self,
        func_name: str,
        fallback_unanswered: list[dict[str, str]] | None,
        explicit_call_id: str = "",
    ) -> str:
        """Return the call_id of the pending ``function_call`` named ``func_name``.

        Prefers the FIFO ``self._pending_function_calls`` queue (which
        survives incremental result submissions).  When that queue is
        empty — a conversation restored without its per-turn state — the
        caller passes ``fallback_unanswered``, the conversation's
        unanswered ``function_call`` items, and the match is made there
        instead.  Either way the matched entry is consumed: the one
        carrying *explicit_call_id* when the result names its call (two
        same-name calls answered out of order must each consume their
        own entry), else the first one named ``func_name``.

        Args:
            func_name: Name of the function whose result is being added.
            fallback_unanswered: The unanswered function calls to match
                when the pending queue is empty, or ``None`` when the
                queue was populated.
            explicit_call_id: The result's ``tool_use_id``, ``""`` when
                it carries none.

        Returns:
            The model's original ``call_id``.

        Raises:
            KISSError: When no pending (or unanswered) function_call
                carries ``func_name`` (``explicit_call_id`` when given).
        """
        wanted = f"named {func_name!r}"
        if explicit_call_id:
            wanted += f" with call_id {explicit_call_id!r}"
        if self._pending_function_calls:
            j = _pending_index(self._pending_function_calls, func_name, explicit_call_id)
            if j is not None:
                call_id = self._pending_function_calls.pop(j)["call_id"]
                if not call_id:
                    raise KISSError(f"Pending function_call for {func_name!r} has empty call_id")
                return call_id
            pending_names = [p.get("name", "") for p in self._pending_function_calls]
            raise KISSError(
                f"No pending function_call {wanted}; pending calls are {pending_names!r}"
            )
        if fallback_unanswered is not None:
            j = _pending_index(fallback_unanswered, func_name, explicit_call_id)
            if j is not None:
                return fallback_unanswered.pop(j)["call_id"]
            if fallback_unanswered:
                fallback_names = [p.get("name", "") for p in fallback_unanswered]
                raise KISSError(
                    f"No unanswered function_call {wanted}; unanswered calls are {fallback_names!r}"
                )
        raise KISSError(
            f"No prior function_call found for tool result {func_name!r}; "
            "cannot append function_call_output without a matching call_id."
        )

    @staticmethod
    def _normalize_input(conversation: list[Any]) -> list[Any]:
        """Drop empty/whitespace-only items from a Responses ``input`` array.

        Both Chat Completions and Responses APIs reject empty or
        whitespace-only text content with ``invalid_request_error``.
        This helper filters:

        * Whole messages whose string ``content`` is empty / whitespace.
        * ``input_text`` / ``output_text`` content parts whose ``text`` is
          empty / whitespace.
        * Messages whose entire content list collapses to nothing.

        Standalone non-message items (``function_call``,
        ``function_call_output``) are passed through verbatim.

        Args:
            conversation: The raw conversation array.

        Returns:
            A new list containing only items safe to send to the API.
        """
        out: list[Any] = []
        for item in conversation:
            if not isinstance(item, dict):
                out.append(item)
                continue
            if item.get("role") is None:
                if item.get("type") == "_kiss_pending_tool_result_attachment":
                    continue
                if item.get("type") == "message":
                    item = dict(item)
                    item["role"] = "assistant"
                else:
                    out.append(item)
                    continue
            content = item.get("content")
            if isinstance(content, str):
                if content.strip():
                    out.append(item)
                continue
            if isinstance(content, list):
                filtered: list[Any] = []
                for part in content:
                    if isinstance(part, dict) and _part_is_blank(part):
                        continue
                    filtered.append(part)
                if filtered:
                    new_item = dict(item)
                    new_item["content"] = filtered
                    out.append(new_item)
        return out

    def _drop_foreign_item_state(self, items: list[Any]) -> list[Any]:
        """Strip what only another vendor can replay from the ``input`` array.

        Output items are replayed verbatim (see
        :meth:`_response_output_items_to_input_items`), so after a hand-off
        between two Responses endpoints (``set_model``) the input carries
        the other vendor's ``reasoning`` items and item ids.  OpenAI
        rejects both: every request after a hop from another vendor's
        model back to an OpenAI model failed with
        ``Missing required parameter: 'input[8].summary'``.  The endpoint's
        ``responses_item_id_prefixes`` tells such items apart.  Only the
        request changes; the conversation keeps them for a hop back.

        Args:
            items: The normalized ``input`` array.

        Returns:
            The array to send.
        """
        from kiss.core.models.model_info import openai_compatible_provider_for_base_url

        provider = openai_compatible_provider_for_base_url(self.base_url or "")
        prefixes = dict(provider.responses_item_id_prefixes) if provider else {}
        if not prefixes:
            return items
        out: list[Any] = []
        for item in items:
            itype = item.get("type") if isinstance(item, dict) else None
            prefix = prefixes.get(itype) if isinstance(itype, str) else None
            if prefix is not None:
                item_id = item.get("id")
                if not (isinstance(item_id, str) and item_id.startswith(prefix)):
                    if itype == "reasoning":
                        continue
                    if "id" in item:
                        item = {k: v for k, v in item.items() if k != "id"}
            out.append(item)
        return out

    # The pending-attachment sentinel counts as native so
    # ``_foreign_items_to_native_input`` leaves it in place; ``_normalize_input``
    # strips it from the request.
    _NATIVE_INPUT_ITEM_TYPES = {
        "function_call",
        "function_call_output",
        "reasoning",
        "item_reference",
        "_kiss_pending_tool_result_attachment",
    }
    _NATIVE_INPUT_PART_TYPES = {
        "input_text",
        "output_text",
        "input_image",
        "input_file",
        "input_audio",
        "refusal",
    }

    @classmethod
    def _is_native_input_item(cls, item: dict[str, Any]) -> bool:
        """Return ``True`` when ``item`` is already a valid Responses input item.

        Native items are standalone Responses items (``function_call``,
        ``function_call_output``, ``reasoning``, ...), messages with plain
        string content, and messages whose content parts all use Responses
        part types (``input_text`` / ``output_text`` / ...).  Foreign items
        — Chat-Completions messages with ``tool_calls`` arrays or
        ``role="tool"``, Anthropic block lists, Gemini messages with an
        ``attachments`` field — enter the conversation when it is handed
        off from another provider's model (e.g. via the Sorcar
        ``set_model`` tool) and require conversion.

        Args:
            item: A conversation item dict.

        Returns:
            ``True`` when the item can be sent to the Responses API as-is.
        """
        itype = item.get("type")
        if itype in cls._NATIVE_INPUT_ITEM_TYPES:
            return True
        role = item.get("role")
        if role is None:
            return True
        if role == "tool" or "tool_calls" in item or item.get("attachments"):
            return False
        content = item.get("content")
        if isinstance(content, list):
            return all(
                not isinstance(part, dict) or part.get("type") in cls._NATIVE_INPUT_PART_TYPES
                for part in content
            )
        return True

    def _foreign_items_to_native_input(self, conversation: list[Any]) -> list[Any]:
        """Convert handed-off foreign conversation items to Responses items.

        When a live conversation is handed off from another provider's
        model (``new_model.conversation = old_model.conversation``, e.g.
        via the Sorcar ``set_model`` tool), it contains OpenAI
        Chat-Completions messages (``tool_calls`` arrays, ``role="tool"``
        messages, ``text`` / ``image_url`` / ``file`` parts), Anthropic
        Messages block lists (``tool_use`` / ``tool_result`` / ``thinking``
        blocks) or Gemini messages (dict tool-call arguments,
        ``attachments`` fields).  Each foreign item is normalized to
        Chat-Completions format via
        :meth:`OpenAICompatibleModel._normalize_message_for_api` and then
        translated to Responses ``input`` items via
        :meth:`OpenAICompatibleModel._chat_message_to_responses_items`.
        Native Responses items pass through unchanged, so the conversion
        is idempotent: every public generation method runs it on the
        whole conversation (the hand-off assigns ``conversation`` directly,
        so there is no single entry point to convert at), and the pass
        must stay a no-op on its own output — :meth:`_is_native_input_item`
        accepts every ``role``-less item and every message whose parts are
        Responses part types, which is exactly what this method emits.

        Args:
            conversation: The conversation, possibly containing foreign items.

        Returns:
            The conversation with every item in Responses input format.
        """
        out: list[Any] = []
        for item in conversation:
            if not isinstance(item, dict) or self._is_native_input_item(item):
                out.append(item)
                continue
            for chat_msg in OpenAICompatibleModel._normalize_message_for_api(item):
                out.extend(OpenAICompatibleModel._chat_message_to_responses_items(chat_msg))
        return out

    @staticmethod
    def _is_valid_json(s: str) -> bool:
        """Return ``True`` if ``s`` decodes as valid JSON.

        Used by the streaming tool-call accumulator to decide whether a
        partial argument buffer assembled from ``arguments.delta`` events
        should be overridden by the full ``arguments`` payload carried in
        a later (or earlier-arriving) ``output_item.added`` event.

        Args:
            s: A candidate JSON string.

        Returns:
            ``True`` if ``json.loads(s)`` succeeds; ``False`` otherwise.
        """
        if not s:
            return False
        try:
            json.loads(s)
        except ValueError:  # json.JSONDecodeError is one
            return False
        return True

    @staticmethod
    def _move_tool_slot(
        tool_calls: dict[int, dict[str, str]],
        item_to_idx: dict[str, int],
        args_from_delta: set[int],
        args_from_added: set[int],
        item_id: str,
        old_idx: int,
        new_idx: int,
    ) -> int:
        """Move a tool-call slot to a new output_index without losing siblings.

        When the destination is occupied by a DIFFERENT item_id (typically
        the result of an earlier provisional allocation), relocate that
        occupant to ``old_idx``, which the moving item has just vacated.
        This guarantees parallel streaming function_call items both
        survive when their real output_indexes arrive out of order.
        """
        if old_idx == new_idx:
            return new_idx
        moving = tool_calls.pop(old_idx)
        occupant = tool_calls.get(new_idx)
        occupant_iid = str(occupant.get("item_id", "") or "") if occupant is not None else ""
        if occupant is not None and occupant_iid and occupant_iid != item_id:
            # old_idx was just popped and nothing re-inserted it, so it is
            # free: the two slots swap places, markers included.
            tool_calls[old_idx] = occupant
            item_to_idx[occupant_iid] = old_idx
            for markers in (args_from_delta, args_from_added):
                if (old_idx in markers) != (new_idx in markers):
                    markers ^= {old_idx, new_idx}
        else:
            if occupant is not None:
                for field_name in ("id", "name", "arguments", "item_id"):
                    if not occupant.get(field_name) and moving.get(field_name):
                        occupant[field_name] = moving[field_name]
                moving = occupant
            _move_markers(args_from_delta, args_from_added, old_idx, new_idx)
        tool_calls[new_idx] = moving
        if item_id:
            item_to_idx[item_id] = new_idx
        return new_idx

    @staticmethod
    def _stream_output_index(event: Any, default: int) -> int:
        """Read ``event.output_index`` defensively.

        Returns ``default`` (``-1`` where the caller must know there is
        none) when ``output_index`` is missing, ``None``, or non-integer.
        Critically, this does NOT collapse ``output_index=0`` to the
        default the way ``int(... or 0)`` would have.
        """
        raw = getattr(event, "output_index", None)
        if raw is None:
            return default
        try:
            return int(raw)
        except (TypeError, ValueError):
            return default

    def _commit_final_text(
        self,
        key: tuple[int, int],
        final_text: str,
        text_part_buffers: dict[tuple[int, int], str],
        text_delta_seen: set[tuple[int, int]],
        thinking: bool = False,
    ) -> str:
        """Record an authoritative final text value for a content part.

        Overrides the per-part buffer with ``final_text``, forwards to the
        token callback the text the deltas did not already stream, and
        returns that text for the caller to append to its ``content``:
        the full value for done-only parts (marking ``key`` as seen so the
        terminal merge doesn't duplicate it), or the missing suffix when
        earlier deltas streamed a strict prefix of the final value (the
        terminal merge forwards it only when the terminal response
        carries the text, which a sparse one does not).  A reasoning part
        (``thinking``) opens the thinking bracket before forwarding, and
        only when there is something to forward.
        """
        old_text = text_part_buffers.get(key, "")
        text_part_buffers[key] = final_text
        if key not in text_delta_seen and final_text:
            text_delta_seen.add(key)
            emitted = final_text
        elif key in text_delta_seen and final_text.startswith(old_text):
            emitted = final_text[len(old_text) :]
        else:
            emitted = ""
        if emitted:
            if thinking:
                self._open_thinking_if_closed()
            self._invoke_token_callback(emitted)
        return emitted

    def _tool_slot_index(
        self,
        event: Any,
        item_id: str,
        call_id: str,
        tool_calls: dict[int, dict[str, str]],
        item_to_idx: dict[str, int],
        args_from_delta: set[int],
        args_from_added: set[int],
        make_room: bool,
    ) -> int:
        """Return the ``tool_calls`` index a streamed function-call event lands in.

        Shared by the ``output_item.added`` / ``output_item.done`` branches
        and the ``function_call_arguments.delta`` / ``.done`` events.  A
        known ``item_id`` keeps its slot, re-keyed via :meth:`_move_tool_slot`
        when the event carries a real ``output_index`` that differs from the
        provisional one (the model's real output ordering must win, or
        parallel tool calls return in the wrong order).  An unknown item
        lands at the event's ``output_index``.  Without one, it joins the
        slot holding its call id, else an argument event that names no
        item continues the last entry (the call being streamed, see
        :func:`_streamed_slot`) and any other event gets an unused index:
        ``len(slots)`` is another call's slot as soon as the indexes are
        not ``0..n-1`` (a reasoning item comes first).

        Args:
            event: The stream event (``output_index`` is read from it).
            item_id: The function-call item id the event belongs to; empty
                when the event carries none.
            call_id: The ``call_id`` of an item event's function call;
                empty when it has none and for argument events.
            tool_calls: Accumulated slots keyed by output index.
            item_to_idx: Map from item id to its slot index.
            args_from_delta: Indices whose arguments came from deltas.
            args_from_added: Indices whose arguments came from ``added``.
            make_room: ``True`` for item events: when the event's
                ``output_index`` holds a different known item, that
                occupant is moved out of the way (``_relocate_slot``).
                Argument events pass ``False`` and join whatever is there.

        Returns:
            The index to use; the caller takes the slot with
            :func:`_streamed_slot` and fills it by its own rules.
        """
        event_idx = self._stream_output_index(event, -1)
        old_idx = item_to_idx.get(item_id) if item_id else None
        if old_idx is not None:
            if 0 <= event_idx != old_idx:
                return self._move_tool_slot(
                    tool_calls,
                    item_to_idx,
                    args_from_delta,
                    args_from_added,
                    item_id,
                    old_idx,
                    event_idx,
                )
            return old_idx
        if event_idx < 0:
            if call_id:
                for idx, slot in tool_calls.items():
                    if slot["id"] == call_id:
                        return idx
            if tool_calls and not make_room and not item_id:
                return next(reversed(tool_calls))
            return max(tool_calls, default=-1) + 1
        if not make_room or not item_id:
            return event_idx
        occupant = tool_calls.get(event_idx)
        occupant_iid = str(occupant.get("item_id", "") or "") if occupant else ""
        if occupant_iid and occupant_iid != item_id:
            self._relocate_slot(
                tool_calls, item_to_idx, args_from_delta, args_from_added, event_idx
            )
        return event_idx

    @staticmethod
    def _relocate_slot(
        tool_calls: dict[int, dict[str, str]],
        item_to_idx: dict[str, int],
        args_from_delta: set[int],
        args_from_added: set[int],
        from_idx: int,
    ) -> None:
        """Move the slot at ``from_idx`` to a fresh index past the maximum.

        Used when a newly-arrived function_call item claims an
        ``output_index`` already occupied by a DIFFERENT item: the occupant
        (typically a provisional allocation) is relocated so both parallel
        tool calls survive.  The occupant's ``item_id`` mapping and
        marker-set membership follow it to the new index.
        """
        free_idx = max(tool_calls) + 1
        relocated = tool_calls.pop(from_idx)
        tool_calls[free_idx] = relocated
        occupant_iid = str(relocated.get("item_id", "") or "")
        if occupant_iid:
            item_to_idx[occupant_iid] = free_idx
        _move_markers(args_from_delta, args_from_added, from_idx, free_idx)

    @staticmethod
    def _input_carries_system_text(items: list[Any], text: str) -> bool:
        """Return whether a ``role="system"`` input item already carries *text*.

        Args:
            items: The normalized ``input`` array about to be sent.
            text: The configured system instruction (cache marker stripped).

        Returns:
            ``True`` when one of the system items has exactly that text
            (:func:`_carries_system_text`).
        """
        return any(_carries_system_text(item, text) for item in items)

    def _prompt_cache_key(self) -> str | None:
        """Return the ``prompt_cache_key`` that names this model's shared prompt, or ``None``.

        With lever ``prefix`` (``Config.cache_prefix_breakpoint``), on a row
        of the route table that takes a key (:attr:`CacheRoute.cache_key`:
        DeepSeek, xAI, Moonshot and Z-AI through OpenRouter): a digest of
        the first shared part of the system prompt (the whole prompt when
        it has no :data:`~kiss.core.models.model.SYSTEM_CACHE_BREAK`), the
        same for every task that starts with that part.  OpenRouter keeps
        the requests of one key on one upstream provider and hands the key
        on to it, so the first request of a task reads what the last task
        left in that provider's cache.

        Returns:
            The key, or ``None`` when the lever is off, the requests are
            on no such row, the caller's extra body names a key of his own
            (one in the model config is kept by the caller of this method),
            or the prompt has no shared part.
        """
        from kiss.core.config import DEFAULT_CONFIG

        if (
            not DEFAULT_CONFIG.cache_prefix_breakpoint
            or (route := self._cache_route()) is None
            or not route.cache_key
            or "prompt_cache_key" in self._extra_body()
        ):
            return None
        shared, _tail = split_system_cache_break(self.model_config.get("system_instruction") or "")
        if not shared:
            return None
        return hashlib.sha256(shared[0].encode("utf-8", "replace")).hexdigest()[:32]

    def _system_prompt_message(self) -> dict[str, Any] | None:
        """Return the leading input message that carries the system prompt, or ``None``.

        With lever ``prefix`` (``Config.cache_prefix_breakpoint``), on a row
        of the route table whose provider honours explicit cache
        breakpoints (:attr:`CacheRoute.leading_role`), the system prompt
        goes as the first input message instead of the ``instructions``
        string, which can carry none: the shared parts end in a breakpoint
        (:func:`_system_prompt_blocks`), so the first request of every task
        that shares them reads them from the cache.  Measured on
        2026-12-06, first request of a second task, with ``instructions``
        and then with the message:

        * A Claude model through OpenRouter takes it as ``system``
          (``claude-haiku-5.5``: read 0 and wrote 22,115 tokens, then read
          21,707 and wrote 37;
          ``evidence/B/prefix_pair_openrouter_claude_haiku55.out``).
        * GPT-5.6 and later take it as ``developer``, on OpenAI's endpoint
          (``gpt-6-luna``: read 0 and wrote 18,513, then read 17,373 and
          wrote 29; ``evidence/B/prefix_pair_openai_gpt6luna.out``) and
          through OpenRouter (read 0 and wrote 6,933, then read 6,624 and
          wrote 29; ``evidence/B/prefix_pair_openrouter_gpt6luna.out``);
          Amazon Bedrock documents the same breakpoint for them
          (https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html).
          From GPT-6.2 on, ``instructions`` are billed uncached on every
          request (``gpt-6.2-sol``, second step of a task: 4,601 tokens
          uncached and none read, then 3 uncached and 4,399 read;
          ``evidence/B/agent_shape_openai_gpt62sol_off_stream.out`` and
          ``..._on_stream.out``).

        With lever ``ttl`` (``Config.cache_long_prefix``) the shared blocks
        ask OpenAI's endpoint for twelve hours instead of thirty minutes,
        written at 2.5 times the input price instead of 1.25.  Measured on
        2026-12-06 with ``gpt-6-luna``, first request of a task that
        started 40 minutes after the last one: read 0 and wrote 6,935
        tokens with the default lifetime, read 6,483 and wrote 29 with
        this one (``evidence/B/ttl_wait_2400_gpt6luna_on.out`` and
        ``..._on+ttl.out``).  No other route is asked: Amazon Bedrock
        documents thirty minutes only and, as OpenRouter's upstream,
        answers the lifetime with HTTP 400
        (``evidence/B/route_matrix_gpt6luna_ttl_amazon-bedrock.out``), and
        OpenRouter documents that it drops a lifetime on the way to Claude.

        Every other model keeps ``instructions``: with breakpoints, Qwen
        through OpenRouter wrote the prompt on every task and read
        nothing, and reads it without them
        (``evidence/B/families_summary.txt``).  So does every model on
        another endpoint (a gateway of the user's own), whatever route
        prefix its name has: what such an endpoint does with a breakpoint
        is not known.  And so does a request whose ``instructions`` the
        caller names himself, in the model config or the extra body, or
        whose ``input`` his extra body names (it is on no row): his field
        would travel beside the message, or replace it (the SDK merges
        the extra body in last) and leave the request without a prompt.

        The message is built for each request and never stored in the
        conversation, so a hand-off to another adapter finds none.  A
        request may carry four breakpoints: the two of the shared blocks
        leave room for the conversation's, which are an explicit one
        (:func:`_with_conversation_breakpoint`) beside the top-level
        ``cache_control`` in a Claude request and the implicit one in a
        GPT request.

        Returns:
            The message, or ``None`` when the prompt goes as ``instructions``:
            the lever is off, the requests are on no row with a leading
            role, or the instruction holds no text.
        """
        from kiss.core.config import DEFAULT_CONFIG

        if (
            not DEFAULT_CONFIG.cache_prefix_breakpoint
            or (route := self._cache_route()) is None
            or not route.leading_role
        ):
            return None
        cache_breakpoint = {"mode": "explicit"}
        if DEFAULT_CONFIG.cache_long_prefix and route.ttl:
            cache_breakpoint["ttl"] = "12h"
        blocks = _system_prompt_blocks(self.model_config["system_instruction"], cache_breakpoint)
        return {"role": route.leading_role, "content": blocks} if blocks else None

    def _shape_responses_kwargs(
        self,
        *,
        input_items: list[Any],
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Translate ``model_config`` + ``input_items`` into Responses kwargs.

        Single source of truth for parameter shaping shared by both
        :meth:`_build_request_kwargs` (normal path) and
        :meth:`_request_with_tools_prompt` (DeepSeek fallback); it first
        re-syncs the SDK client with the current endpoint inputs
        (:meth:`_ensure_client`).

        Translations applied:

        * ``system_instruction`` → top-level ``instructions=``, or the
          leading message of :meth:`_system_prompt_message`.
        * ``reasoning_effort`` → ``reasoning.effort`` (merged into a
          shallow-copy of any caller-supplied ``reasoning`` dict so the
          caller's config is never mutated).  Whenever an effort is sent,
          ``reasoning.summary`` defaults to ``"auto"`` — OpenAI returns
          reasoning items with EMPTY summaries (and emits zero
          ``response.reasoning_summary_text.delta`` stream events) unless
          the request explicitly opts in, so without this default no
          thinking tokens would ever be revealed.  A caller-supplied
          ``summary`` always wins.
        * ``max_tokens`` / ``max_completion_tokens`` → ``max_output_tokens``
          (``max_completion_tokens`` wins when both are set).
        * ``response_format`` → ``text.format`` (Responses-API shape).
        * Chat-Completions ``tool_choice`` (``{"type":"function",
          "function":{...}}``) → flat Responses shape.
        * ``enable_cache`` (v2-internal flag) is stripped.
        * OpenRouter Anthropic prompt-caching ``cache_control`` is added.

        Args:
            input_items: The raw conversation array.  Whitespace-only
                items are filtered; a :class:`KISSError` is raised if
                everything is empty.
            tools: Pre-flattened Responses-API tool list, or ``None``.

        Returns:
            A kwargs dict ready to pass to ``client.responses.create(...)``.

        Raises:
            KISSError: When the conversation is empty after normalisation.
        """
        self._ensure_client()
        kwargs = self._config_request_params()
        system_instruction = self.system_instruction_text()
        reasoning_effort = kwargs.pop("reasoning_effort", None)

        max_tokens = kwargs.pop("max_tokens", None)
        max_completion_tokens = kwargs.pop("max_completion_tokens", None)
        if "max_output_tokens" not in kwargs:
            if max_completion_tokens is not None:
                kwargs["max_output_tokens"] = max_completion_tokens
            elif max_tokens is not None:
                kwargs["max_output_tokens"] = max_tokens

        response_format = kwargs.pop("response_format", None)
        if response_format is not None:
            existing_text = kwargs.get("text")
            text_cfg = dict(existing_text) if isinstance(existing_text, dict) else {}
            text_cfg["format"] = _hoist(response_format, "json_schema")
            kwargs["text"] = text_cfg

        kwargs["model"] = self._api_model_name
        normalized = self._drop_foreign_item_state(self._normalize_input(input_items))
        normalized = checked_nonempty(normalized)
        kwargs["input"] = normalized

        # A conversation handed over from a Chat Completions model
        # (``set_model``, the fallback switch) already carries the configured
        # prompt as its ``role="system"`` message, which travels through
        # ``input`` verbatim; adding ``instructions`` too would send it twice.
        # The leading message replaces that copy: it is the one every task
        # sends, byte for byte and with its cache breakpoints.  A copy that
        # holds more than the prompt (an image beside the text) cannot be
        # replaced, and is then the request's one prompt, as before.  So is
        # the request of a caller who placed a breakpoint of his own in the
        # conversation: four are all a request may carry.
        if system_instruction:
            leading = self._system_prompt_message()
            rest = [
                item for item in normalized if not _is_system_prompt(item, system_instruction)
            ]
            if (
                leading is not None
                and not self._input_carries_system_text(rest, system_instruction)
                and not _carries_cache_breakpoint(normalized)
            ):
                route = self._cache_route()
                if route is not None and route.conversation_breakpoint:
                    rest = _with_conversation_breakpoint(rest)
                kwargs["input"] = [leading, *rest]
            elif not self._input_carries_system_text(normalized, system_instruction):
                kwargs["instructions"] = system_instruction
        reasoning_cfg = kwargs.get("reasoning")
        reasoning_cfg = dict(reasoning_cfg) if isinstance(reasoning_cfg, dict) else {}
        if reasoning_effort is not None:
            reasoning_cfg["effort"] = reasoning_effort
        if "effort" in reasoning_cfg:
            reasoning_cfg.setdefault("summary", "auto")
            kwargs["reasoning"] = reasoning_cfg
        if self.keeps_reasoning_turns():
            # The keep-K policy: the reasoning of earlier turns is not
            # rendered (the agent starts a turn every few steps).
            reasoning_cfg.setdefault("context", "current_turn")
            kwargs["reasoning"] = reasoning_cfg
        kwargs.pop("tools", None)
        tool_choice = kwargs.pop("tool_choice", None)
        parallel_tool_calls = kwargs.pop("parallel_tool_calls", None)
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = _hoist(tool_choice, "function")
            if parallel_tool_calls is not None:
                kwargs["parallel_tool_calls"] = parallel_tool_calls

        cache_key = self._prompt_cache_key()
        if cache_key:
            kwargs.setdefault("prompt_cache_key", cache_key)
        self._sanitize_stream_options(kwargs)
        return self._finish_request_kwargs(kwargs, _RESPONSES_REQUEST_PARAMS, "OpenAI Responses")

    def _validate_function_call_conversation(self, strict: bool = True) -> list[dict[str, str]]:
        """Return every ``function_call`` item that still lacks its ``function_call_output``.

        Walks the entire conversation (not just the trailing run).  The
        single scan serves two callers:

        * the guard of every new generation (``strict``), which also
          rejects what the Responses API would reject — a
          ``function_call_output`` with no prior matching
          ``function_call`` (orphan outputs in restored/mutated
          conversations), a duplicate ``function_call_output`` for the
          same ``call_id``, a ``function_call`` / ``function_call_output``
          missing its ``call_id``, and a user message ahead of pending
          outputs — locally, so callers see the problem immediately
          instead of paying for a wasted round-trip;
        * the fallback of
          :meth:`add_function_results_to_conversation_and_return` when
          the in-memory pending queue has been lost (process restart /
          object reconstruction from a serialized conversation), which
          only collects the outstanding calls (``strict=False``): an
          id-less call or an orphan output is skipped there and left for
          the next generation's guard to report.

        Args:
            strict: Raise on the contract violations listed above instead
                of skipping the offending item.

        Returns:
            ``{"name": ..., "call_id": ...}`` dicts of the unanswered prior
            function_calls, in declaration order.  Empty when every prior
            ``function_call`` has been answered.

        Raises:
            KISSError: If ``strict`` and any of the conditions above is
                detected.
        """
        seen_calls: set[str] = set()
        answered_calls: set[str] = set()
        outstanding: list[dict[str, str]] = []
        for item in self.conversation:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            call_id = str(item.get("call_id", "") or "")
            if strict and item.get("role") == "user" and outstanding:
                raise KISSError(
                    "user message appears before function_call_output "
                    f"items for pending call_ids: {[p['call_id'] for p in outstanding]!r}"
                )
            if itype == "function_call":
                name = str(item.get("name", "") or "")
                if strict:
                    if not call_id:
                        raise KISSError("function_call item missing call_id")
                    if not name:
                        raise KISSError(f"function_call item missing name for call_id {call_id!r}")
                    if not isinstance(item.get("arguments", ""), str):
                        raise KISSError(
                            f"function_call.arguments must be a string for call_id {call_id!r}"
                        )
                    if call_id in seen_calls:
                        raise KISSError(f"Duplicate function_call call_id: {call_id!r}")
                if call_id:
                    seen_calls.add(call_id)
                    outstanding.append({"name": name, "call_id": call_id})
            elif itype == "function_call_output":
                if strict:
                    if not call_id:
                        raise KISSError("function_call_output item missing call_id")
                    if "output" not in item:
                        raise KISSError(
                            f"function_call_output missing output for call_id {call_id!r}"
                        )
                    if not isinstance(item.get("output"), str):
                        raise KISSError(
                            f"function_call_output.output must be a string for call_id {call_id!r}"
                        )
                    if call_id not in seen_calls:
                        raise KISSError(
                            f"function_call_output has no prior function_call: {call_id!r}"
                        )
                    if call_id in answered_calls:
                        raise KISSError(f"Duplicate function_call_output for call_id: {call_id!r}")
                answered_calls.add(call_id)
                for j, pending in enumerate(outstanding):
                    if pending["call_id"] == call_id:
                        outstanding.pop(j)
                        break
        return outstanding

    def _ensure_no_pending_function_calls(self) -> None:
        """Reject new generations while prior ``function_call`` outputs are pending.

        The Responses-API conversation contract requires every
        model-produced ``function_call`` to have a matching
        ``function_call_output`` before the next request.  Sending a
        partial conversation (e.g. with two ``function_call`` items but
        only one ``function_call_output``) is rejected by the API and
        wastes a round-trip.  Fail locally so the caller sees the
        problem immediately.

        Validates BOTH the in-memory ``_pending_function_calls`` queue
        and the conversation itself, since restored / reconstructed
        conversations may have prior ``function_call`` items without a
        populated pending queue.

        Raises:
            KISSError: When any ``function_call`` in the conversation or
                pending queue has not yet received a matching
                ``function_call_output``.
        """
        pending = [
            p.get("call_id") or p.get("name") or "<unknown>" for p in self._pending_function_calls
        ]
        outstanding = [p["call_id"] for p in self._validate_function_call_conversation()]
        if pending or outstanding:
            raise KISSError(
                "Cannot generate a new response while function_call outputs "
                f"are still pending for call_ids/names: {pending or outstanding!r}"
            )

    def _sanitize_stream_options(self, kwargs: dict[str, Any]) -> None:
        """Keep only the ``stream_options`` sub-keys the Responses API declares.

        ``stream_options`` exists on both transports but with different
        shapes: Chat Completions accepts ``include_usage`` (a config written
        for it would carry that), while the Responses API declares only
        ``include_obfuscation`` and reports the totals in its terminal
        ``response.completed`` event instead.  The same reporting rule as
        for top-level parameters applies to the nested dict, so a
        legitimate ``include_obfuscation`` survives and anything else is
        named in a warning.

        Args:
            kwargs: The request kwargs; mutated in place.
        """
        options = kwargs.get("stream_options")
        if not isinstance(options, dict):
            return
        kept = self._keep_supported_request_params(
            options, _RESPONSES_STREAM_OPTION_KEYS, "OpenAI Responses stream_options"
        )
        if kept:
            kwargs["stream_options"] = kept
        else:
            kwargs.pop("stream_options")

    def _build_request_kwargs(self, *, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        """Assemble the kwargs dict for ``client.responses.create(...)``.

        Thin wrapper around :meth:`_shape_responses_kwargs` that uses the
        current ``self.conversation`` as the input array.

        Args:
            tools: Pre-flattened Responses-API tool list, or ``None`` for a
                tool-less call.

        Returns:
            The kwargs dict.
        """
        self._ensure_no_pending_function_calls()
        return self._shape_responses_kwargs(input_items=self.conversation, tools=tools)

    @staticmethod
    def _reasoning_inner_index(event: Any) -> int:
        """Return the reasoning event's inner (summary or content) index.

        Avoids the ``or``-truthiness trap that mis-keys ``summary_index=0``
        as missing and falls back to ``content_index``.  Treats only
        ``None`` (or values that can't be coerced to ``int``) as absent.

        Args:
            event: A reasoning_text / reasoning_summary_text streaming event.

        Returns:
            The matched index as ``int``; ``0`` when absent or malformed.
        """
        for attr in ("summary_index", "content_index"):
            value = getattr(event, attr, None)
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return 0
        return 0

    @staticmethod
    def _raw_items_have_message_text(items: list[dict[str, Any]]) -> bool:
        """Return ``True`` iff ``items`` already carry an assistant text part.

        Used by the conversation-replay branches to decide whether
        streamed assistant text needs to be appended manually after
        replaying ``response.output`` items verbatim — some gateways
        emit text deltas during streaming but omit the corresponding
        ``message`` item from the terminal ``response.output``, which
        would silently drop the assistant text from the conversation.

        Args:
            items: The list returned by
                :meth:`_response_output_items_to_input_items`.

        Returns:
            ``True`` when at least one item carries non-empty
            ``output_text`` / ``refusal`` content or a non-empty
            assistant string content.
        """
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "message" and item.get("role") != "assistant":
                continue
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                return True
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") not in ("output_text", "refusal"):
                        continue
                    text = str(part.get("text") or part.get("refusal") or "")
                    if text.strip():
                        return True
        return False

    @staticmethod
    def _part_final_text(part: Any) -> str | None:
        """Return the text of a message content part the stream finalised.

        Args:
            part: An ``output_text`` or ``refusal`` content part object
                (from a ``message`` item or a ``content_part.done`` event).

        Returns:
            The part's text (``""`` when the field is empty), or ``None``
            when the part is of neither type and carries no text.
        """
        ptype = getattr(part, "type", "") if part is not None else ""
        if ptype == "output_text":
            return str(getattr(part, "text", "") or "")
        if ptype == "refusal":
            return str(getattr(part, "refusal", "") or "")
        return None

    @staticmethod
    def _streamed_call_item(tc: dict[str, str]) -> dict[str, Any]:
        """Build the conversation ``function_call`` item for a streamed call.

        Args:
            tc: A ``{"id", "name", "arguments"[, "item_id"]}`` tool-call
                dict collected by :meth:`_consume_stream_events`.

        Returns:
            The Responses-API ``function_call`` input item; the stream's
            item id is kept under ``id`` when the provider sent one.
        """
        return _function_call_item(
            tc.get("id", ""), tc.get("name", ""), tc.get("arguments", ""), tc.get("item_id", "")
        )

    def _consume_stream(
        self,
        stream: Any,
    ) -> tuple[str, list[dict[str, str]], Any, _StreamOrder]:
        """Consume a Responses stream under an abort watchdog.

        :meth:`~kiss.core.models.model.Model._watched_events` aborts the
        request the moment the user presses Stop or the provider goes
        silent for ``stream_stall_timeout`` seconds; a bare ``for event
        in stream`` would hold the agent inside ``recv()`` until the
        client's own 30-minute timeout expires
        (``reports/stop_button_delay_2026-08-05.html``).  It also releases
        the watchdog when :meth:`_consume_stream_events` raises from
        *inside* the loop on ``response.failed`` / ``response.incomplete``.

        Args:
            stream: The streaming iterator returned by the SDK.

        Returns:
            ``(content, tool_calls, response, order)`` — see
            :meth:`_consume_stream_events`.
        """
        with self._watched_events(stream, "openai-responses-stream-abort-watchdog") as events:
            return self._consume_stream_events(events)

    def _consume_stream_events(
        self,
        events: Any,
    ) -> tuple[str, list[dict[str, str]], Any, _StreamOrder]:
        """Drive callbacks from streaming events and collect final state.

        Walks every SSE event from the Responses streaming API:

        * ``response.output_text.delta`` — forwarded to ``token_callback``
          and accumulated into the returned ``content`` string.
        * ``response.reasoning_text.delta`` and
          ``response.reasoning_summary_text.delta`` — forwarded to
          ``token_callback`` while bracketed by ``thinking_callback(True)``
          / ``thinking_callback(False)``.
        * ``response.output_item.added`` carrying a ``function_call`` item —
          seeds a new tool-call accumulator with the ``call_id`` and ``name``.
        * ``response.function_call_arguments.delta`` — accumulates argument
          chunks for the matching tool-call.
        * ``response.completed`` — captures the final response object.

        Args:
            events: The stop/stall-aware iterator over the SDK stream.

        Returns:
            ``(content, tool_calls, response, order)`` where ``tool_calls``
            is a list of ``{"id": call_id, "name": name, "arguments":
            args_json}`` dicts in declaration order, ``response`` is the
            final response object from the terminal ``response.completed``
            event (or the last event seen as a fallback) and ``order`` the
            output indexes the events revealed.
        """
        content = ""
        tool_calls: dict[int, dict[str, str]] = {}
        args_from_delta: set[int] = set()
        args_from_added: set[int] = set()
        item_to_idx: dict[str, int] = {}
        text_part_buffers: dict[tuple[int, int], str] = {}
        added_message_buffers: dict[tuple[int, int], str] = {}
        text_delta_seen: set[tuple[int, int]] = set()
        reasoning_delta_seen: set[tuple[int, int]] = set()
        reasoning_part_buffers: dict[tuple[int, int], str] = {}
        response: Any = None
        saw_completed = False
        item_output_indexes: dict[str, int] = {}
        self._bill_open_generation()

        for event in events:
            etype = str(getattr(event, "type", "") or "")
            if etype == "response.created":
                # Until an event reports usage, the provider's record of
                # this generation is its bill (``_bill_open_generation``).
                created = getattr(event, "response", None)
                self._note_open_generation(str(_get_attr_or_key(created, "id") or ""))
            ev_item_id = str(getattr(event, "item_id", "") or "")
            if not ev_item_id:
                nested_item = getattr(event, "item", None)
                if nested_item is not None:
                    ev_item_id = str(getattr(nested_item, "id", "") or "")
            if ev_item_id:
                ev_output_idx = self._stream_output_index(event, -1)
                if ev_output_idx >= 0:
                    item_output_indexes[ev_item_id] = ev_output_idx

            if etype in (
                "response.output_text.delta",
                "response.refusal.delta",
            ):
                self._close_thinking_if_open()
                key = (self._stream_output_index(event, 0), _content_index(event))
                text_delta_seen.add(key)
                delta = getattr(event, "delta", "") or ""
                text_part_buffers[key] = text_part_buffers.get(key, "") + delta
                content += delta
                self._invoke_token_callback(delta)
            elif etype in (
                "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta",
            ):
                self._open_thinking_if_closed()
                output_index = self._stream_output_index(event, 0)
                inner_index = self._reasoning_inner_index(event)
                key = (output_index, inner_index)
                reasoning_delta_seen.add(key)
                delta = getattr(event, "delta", "") or ""
                reasoning_part_buffers[key] = reasoning_part_buffers.get(key, "") + delta
                self._invoke_token_callback(delta)
            elif etype in (
                "response.reasoning_text.done",
                "response.reasoning_summary_text.done",
            ):
                key = (self._stream_output_index(event, 0), self._reasoning_inner_index(event))
                self._commit_final_text(
                    key,
                    str(getattr(event, "text", "") or ""),
                    reasoning_part_buffers,
                    reasoning_delta_seen,
                    thinking=True,
                )
                self._close_thinking_if_open()
            elif etype in (
                "response.output_text.done",
                "response.refusal.done",
            ):
                self._close_thinking_if_open()
                key = (self._stream_output_index(event, 0), _content_index(event))
                if etype == "response.output_text.done":
                    final_text = str(getattr(event, "text", "") or "")
                else:
                    final_text = str(getattr(event, "refusal", "") or "")
                content += self._commit_final_text(
                    key, final_text, text_part_buffers, text_delta_seen
                )
            elif etype == "response.content_part.done":
                self._close_thinking_if_open()
                key = (self._stream_output_index(event, 0), _content_index(event))
                part_text = self._part_final_text(getattr(event, "part", None))
                if part_text is not None:
                    content += self._commit_final_text(
                        key, part_text, text_part_buffers, text_delta_seen
                    )
            elif etype == "response.output_item.added":
                self._close_thinking_if_open()
                item = getattr(event, "item", None)
                if item is not None and getattr(item, "type", "") == "message":
                    output_index = self._stream_output_index(event, 0)
                    parts = getattr(item, "content", None) or []
                    for content_index, part in enumerate(parts):
                        part_text = self._part_final_text(part)
                        if part_text is None:
                            continue
                        key = (output_index, content_index)
                        added_message_buffers[key] = part_text
                elif item is not None and getattr(item, "type", "") == "function_call":
                    item_id = str(getattr(item, "id", "") or "")
                    call_id = str(getattr(item, "call_id", "") or "")
                    name = str(getattr(item, "name", "") or "")
                    args = str(getattr(item, "arguments", "") or "")
                    idx = self._tool_slot_index(
                        event,
                        item_id,
                        call_id,
                        tool_calls,
                        item_to_idx,
                        args_from_delta,
                        args_from_added,
                        make_room=True,
                    )
                    slot = _streamed_slot(tool_calls, idx, _new_tool_slot())
                    if call_id and not slot.get("id"):
                        slot["id"] = call_id
                    if name and not slot.get("name"):
                        slot["name"] = name
                    if args:
                        if not slot.get("arguments") or idx in args_from_delta:
                            slot["arguments"] = args
                        args_from_added.add(idx)
                    if item_id:
                        slot["item_id"] = item_id
                        item_to_idx[item_id] = idx
            elif etype in (
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
            ):
                self._close_thinking_if_open()
                item_id = str(getattr(event, "item_id", "") or "")
                idx = self._tool_slot_index(
                    event,
                    item_id,
                    "",
                    tool_calls,
                    item_to_idx,
                    args_from_delta,
                    args_from_added,
                    make_room=False,
                )
                slot = _streamed_slot(tool_calls, idx, _new_tool_slot())
                if item_id and not slot.get("item_id"):
                    slot["item_id"] = item_id
                    item_to_idx[item_id] = idx
                if etype == "response.function_call_arguments.done":
                    final_args = getattr(event, "arguments", None)
                    if final_args is not None:
                        slot["arguments"] = str(final_args)
                else:
                    arg_delta: str = str(getattr(event, "delta", "") or "")
                    if idx in args_from_added and arg_delta:
                        existing_arg_str: str = str(slot.get("arguments", "") or "")
                        if existing_arg_str == arg_delta or self._is_valid_json(existing_arg_str):
                            arg_delta = ""
                    slot["arguments"] += arg_delta
                    if arg_delta:
                        args_from_delta.add(idx)
            elif etype in (
                "response.output_item.done",
                "response.output_item.completed",
            ):
                item = getattr(event, "item", None)
                if item is not None and getattr(item, "type", "") == "function_call":
                    self._close_thinking_if_open()
                    item_id = str(getattr(item, "id", "") or "")
                    call_id = str(getattr(item, "call_id", "") or "")
                    idx = self._tool_slot_index(
                        event,
                        item_id,
                        call_id,
                        tool_calls,
                        item_to_idx,
                        args_from_delta,
                        args_from_added,
                        make_room=True,
                    )
                    slot = _streamed_slot(tool_calls, idx, _new_tool_slot())
                    name = str(getattr(item, "name", "") or "")
                    if call_id:
                        slot["id"] = call_id
                    if name:
                        slot["name"] = name
                    raw_args = getattr(item, "arguments", None)
                    if raw_args is not None:
                        slot["arguments"] = str(raw_args)
                    if item_id:
                        slot["item_id"] = item_id
                        item_to_idx[item_id] = idx
                elif item is not None and getattr(item, "type", "") == "message":
                    self._close_thinking_if_open()
                    output_index = self._stream_output_index(event, 0)
                    parts = getattr(item, "content", None) or []
                    for content_index, part in enumerate(parts):
                        part_text = self._part_final_text(part)
                        if part_text is None:
                            continue
                        content += self._commit_final_text(
                            (output_index, content_index),
                            part_text,
                            text_part_buffers,
                            text_delta_seen,
                        )
            elif etype in ("response.failed", "error", "response.incomplete"):
                resp = getattr(event, "response", None)
                # Any usage the failed or truncated response carries was
                # billed: stored before the thinking callback runs, which
                # a Stop can interrupt.
                self._rejected_response = resp
                # (The payload of a bare ``error`` event is a plain dict.)
                if _get_attr_or_key(resp, "usage") is not None:
                    self._note_open_generation("")
                self._close_thinking_if_open()
                # A bare ``error`` event carries the error itself.
                detail = self._failure_detail(resp) or self._failure_detail(event)
                status = "incomplete" if etype == "response.incomplete" else "failed"
                ending = status if status == "incomplete" else f"with {etype}"
                raise _terminal_response_error(
                    status,
                    self._incomplete_reason(resp),
                    f"Responses API stream ended {ending}",
                    detail,
                    self._failure_code(resp) or self._failure_code(event),
                    content,
                )
            elif etype == "response.completed":
                saw_completed = True
                response = getattr(event, "response", None)
                self._note_open_generation("")
                # Terminal event: the payload above carries the full output
                # and usage, so nothing after it is needed.  Stop reading
                # instead of draining the stream to EOF — a connection that
                # drops (or stalls) while delivering those trailing bytes
                # would otherwise discard this complete response, and the
                # agent loop's retry would regenerate (and re-bill) the
                # same answer: the "repeated request and response" the
                # user sees with flaky provider connections.
                break

        # The completed response is already billed: anything that raises
        # from here on (the closing thinking callback, a failed status, a
        # parse error, a token callback interrupted by a Stop, the
        # caller's tool-call validation) must leave its usage for the
        # agent's partial-usage drain.  The public generation methods
        # clear the slot when they hand the response to their caller.
        self._rejected_response = response
        self._close_thinking_if_open()
        if not saw_completed:
            raise KISSError(
                "Responses API stream ended without a terminal response.completed event."
            )
        if response is None:
            raise KISSError("Responses API stream completed without a response payload.")

        all_text_keys = set(text_part_buffers.keys()) | set(added_message_buffers.keys())
        message_output_index = min(key[0] for key in all_text_keys) if all_text_keys else None

        self._raise_for_failed_response(response)

        final_content, final_tool_calls = self._parse_non_streaming(response)
        if self._response_has_message_text(response):
            if final_content.startswith(content):
                suffix = final_content[len(content) :]
                if suffix:
                    self._invoke_token_callback(suffix)
            content = final_content
        else:
            for key, added_text in added_message_buffers.items():
                if key in text_delta_seen:
                    continue
                if key in text_part_buffers:
                    continue
                text_part_buffers[key] = added_text
                if added_text:
                    content += added_text
                    self._invoke_token_callback(added_text)
                    text_delta_seen.add(key)
            if text_part_buffers:
                content = "".join(text_part_buffers[k] for k in sorted(text_part_buffers))
        call_id_to_idx: dict[str, int] = {
            str(slot.get("id", "")): idx
            for idx, slot in tool_calls.items()
            if str(slot.get("id", ""))
        }
        terminal_call_ids: set[str] = set()
        for final_tc in final_tool_calls:
            iid = final_tc.get("item_id", "")
            fcid = final_tc.get("id", "")
            fname = final_tc.get("name", "")
            if fcid and fcid in terminal_call_ids:
                # Folded into the slot of the first, the two would reach
                # the caller as one call with the second's name.
                raise KISSError(
                    f"Responses API returned function_call with a duplicate call_id: {final_tc!r}"
                )
            terminal_call_ids.add(fcid)
            if iid and iid in item_to_idx:
                idx = item_to_idx[iid]
            elif fcid and fcid in call_id_to_idx:
                idx = call_id_to_idx[fcid]
            else:
                if not iid and not fcid and not fname:
                    if tool_calls:
                        continue
                    raise KISSError(
                        "Responses API returned identityless function_call without id/call_id/name"
                    )
                idx = int(final_tc["output_index"])
                occupant = tool_calls.get(idx, {})
                if (iid or fcid) and (occupant.get("item_id") or occupant.get("id")):
                    # A call the stream never carried, at a position a
                    # streamed call holds: a sparse terminal list is not
                    # indexed like the stream, and both calls are real.
                    idx = max(tool_calls) + 1
            slot = tool_calls.setdefault(idx, _new_tool_slot())
            if final_tc.get("id"):
                slot["id"] = final_tc["id"]
                call_id_to_idx[final_tc["id"]] = idx
            if final_tc.get("name"):
                slot["name"] = final_tc["name"]
            if "arguments" in final_tc:
                slot["arguments"] = final_tc["arguments"]
            if not slot.get("item_id") and iid:
                slot["item_id"] = iid
                item_to_idx[iid] = idx

        ordered: list[dict[str, str]] = []
        for k in sorted(tool_calls):
            slot = tool_calls[k]
            slot.setdefault("output_index", str(k))
            ordered.append(slot)
        return content, ordered, response, _StreamOrder(item_output_indexes, message_output_index)

    @classmethod
    def _response_output(cls, response: Any) -> list[Any]:
        """Return ``response.output`` for both SDK objects and plain dicts.

        Args:
            response: A Responses-API response object (SDK model or
                plain dict).

        Returns:
            The ``output`` list (or ``[]`` when absent).
        """
        return _get_attr_or_key(response, "output", []) or []

    def _raise_for_failed_response(self, response: Any) -> None:
        """Raise :class:`KISSError` for terminal ``failed`` / ``incomplete`` statuses.

        Args:
            response: A Responses-API response object (streaming-final or
                non-streaming) carrying a ``status``, optional ``error``,
                and optional ``incomplete_details``.

        Raises:
            KISSError: When ``response.status`` is either ``"failed"`` or
                ``"incomplete"``.  The Responses API can terminate a
                response in either state; both must be surfaced to the
                caller so partial / truncated ``output`` (e.g. a
                half-formed ``function_call.arguments`` string) is never
                silently treated as a successful generation.  Whatever
                usage the response carries was billed: both callers
                recorded it in ``_rejected_response`` (for
                :meth:`take_partial_usage_response`) before calling this.
                See :func:`_terminal_response_error` for the typed
                subclasses an ``incomplete`` response raises.
        """
        status = _get_attr_or_key(response, "status")
        if status not in ("failed", "incomplete"):
            return
        raise _terminal_response_error(
            status,
            self._incomplete_reason(response),
            f"Responses API returned {status} response",
            self._failure_detail(response),
            self._failure_code(response),
            _get_attr_or_key(response, "output_text", "") or "",
        )

    @staticmethod
    def _incomplete_reason(response: Any) -> str:
        """Return ``response.incomplete_details.reason`` (``""`` when absent).

        Args:
            response: A Responses-API response (SDK object or dict) or ``None``.
        """
        details = _get_attr_or_key(response, "incomplete_details")
        return str(_get_attr_or_key(details, "reason", "") or "")

    @staticmethod
    def _failure_detail(carrier: Any) -> str:
        """Return the error message or truncation reason *carrier* reports.

        Args:
            carrier: A response, a stream event, or ``None``; SDK object
                or dict.  A failed response carries ``error.message``, a
                truncated one ``incomplete_details.reason``, and the
                stream's bare ``error`` event its ``message`` directly
                (``error.message`` on some gateways).

        Returns:
            The message, else the reason, else ``""``.
        """
        err = _get_attr_or_key(carrier, "error")
        details = _get_attr_or_key(carrier, "incomplete_details")
        return str(
            _get_attr_or_key(err, "message", "")
            or _get_attr_or_key(details, "reason", "")
            or _get_attr_or_key(carrier, "message", "")
            or ""
        )

    @staticmethod
    def _failure_code(carrier: Any) -> str | int | None:
        """Return the provider's error code *carrier* reports, if any.

        Args:
            carrier: As for :meth:`_failure_detail`: a failed response
                carries ``error.code``, the stream's bare ``error`` event
                its ``code`` directly.  OpenAI's code is a string, a
                gateway's the number of the upstream HTTP status.
        """
        err = _get_attr_or_key(carrier, "error")
        code = _get_attr_or_key(err, "code") or _get_attr_or_key(carrier, "code")
        return code if isinstance(code, (str, int)) else None

    @classmethod
    def _response_has_message_text(cls, response: Any) -> bool:
        """Return True iff ``response.output`` contains a message/refusal part.

        Used by the streaming terminal-merge logic to decide whether the
        final completed-response text should override partial streamed
        deltas.  This must return ``True`` even when the message's text
        is empty so that filtered/refused finalizations correctly clear
        any speculative deltas.

        Args:
            response: A non-streaming Responses-API response object (or
                the terminal ``response.completed.response`` payload).

        Returns:
            ``True`` if at least one ``message`` item carries an
            ``output_text`` or ``refusal`` content part; ``False``
            otherwise.
        """
        for item in cls._response_output(response):
            if _get_attr_or_key(item, "type", "") != "message":
                continue
            for part in _get_attr_or_key(item, "content", []) or []:
                if _get_attr_or_key(part, "type", "") in (
                    "output_text",
                    "refusal",
                ):
                    return True
        return False

    @classmethod
    def _parse_non_streaming(
        cls,
        response: Any,
    ) -> tuple[str, list[dict[str, str]]]:
        """Extract text + tool calls from a non-streaming Responses object.

        Args:
            response: The object returned by
                ``client.responses.create(stream=False)``.

        Returns:
            ``(content, tool_calls)`` where ``content`` is the concatenated
            ``output_text`` from every assistant message and ``tool_calls``
            is a list of ``{"id","name","arguments"}`` dicts; ``arguments``
            is absent when the item has none (or null), so that the
            streamed arguments of a sparse terminal item are kept.
        """
        text_chunks: list[str] = []
        tool_calls: list[dict[str, str]] = []
        for output_index, item in enumerate(cls._response_output(response)):
            itype = _get_attr_or_key(item, "type", "")
            if itype == "message":
                for part in _get_attr_or_key(item, "content", []) or []:
                    ptype = _get_attr_or_key(part, "type", "")
                    if ptype == "output_text":
                        text_chunks.append(_get_attr_or_key(part, "text", "") or "")
                    elif ptype == "refusal":
                        text_chunks.append(_get_attr_or_key(part, "refusal", "") or "")
            elif itype == "function_call":
                call = {
                    "id": str(_get_attr_or_key(item, "call_id", "") or ""),
                    "name": str(_get_attr_or_key(item, "name", "") or ""),
                    "item_id": str(_get_attr_or_key(item, "id", "") or ""),
                    "output_index": str(output_index),
                }
                arguments = _get_attr_or_key(item, "arguments")
                if arguments is not None:
                    call["arguments"] = str(arguments or "")
                tool_calls.append(call)
        return "".join(text_chunks), tool_calls

    @classmethod
    def _response_output_items_to_input_items(
        cls,
        response: Any,
    ) -> list[dict[str, Any]]:
        """Serialize ``response.output`` items into Responses ``input`` items.

        The Responses API recommends replaying prior ``response.output``
        items verbatim as the next request's ``input`` array when not
        using ``previous_response_id``.  This preserves reasoning items,
        message items, function_call items, and any other future item
        type — in their original order — so reasoning models that emit
        ``reasoning``/``function_call`` pairs keep working across turns.

        Args:
            response: The raw Responses-API object (or the ``response``
                field of the terminating ``response.completed`` event).

        Returns:
            A list of dicts ready to append to ``self.conversation``.
            Empty when ``response.output`` is absent or empty.
        """
        items: list[dict[str, Any]] = []
        for item in cls._response_output(response):
            if hasattr(item, "model_dump"):
                try:
                    d = item.model_dump(exclude_none=True)
                except Exception:  # noqa: BLE001 - SDK can raise on partials
                    d = None
                    logger.debug("Failed to model_dump response.output item", exc_info=True)
            elif isinstance(item, dict):
                d = dict(item)
            else:
                d = None
            if isinstance(d, dict):
                items.append(d)
        return items

    @staticmethod
    def _build_function_calls(
        tool_calls: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Turn raw ``{"id","name","arguments_json"}`` dicts into call entries.

        Args:
            tool_calls: Raw tool-call dicts collected from streaming or
                non-streaming responses.

        Returns:
            A list of ``{"id","name","arguments":<dict>}`` dicts where
            ``arguments`` is the JSON-decoded argument object (or ``{}``
            if decoding fails).
        """
        return [
            _function_call_entry(tc.get("id", ""), tc.get("name", ""), tc.get("arguments") or "{}")
            for tc in tool_calls
        ]

    def generate(self) -> tuple[str, Any]:
        """Generate a response with no tools.

        Returns:
            ``(content, response)`` where ``content`` is the assistant
            text and ``response`` is the raw Responses-API object (or the
            final ``response`` field of the terminating ``response.completed``
            event when streaming).
        """
        self.conversation = self._foreign_items_to_native_input(self.conversation)
        kwargs = self._build_request_kwargs(tools=None)
        content, _tc, response, _order = self._request_response(kwargs)

        if self._is_deepseek_reasoning_model():
            content = _extract_deepseek_reasoning(content)
            if content.strip():
                self.conversation.append({"role": "assistant", "content": content})
            self._rejected_response = None
            return content, response

        raw_items = self._response_output_items_to_input_items(response)
        if raw_items:
            self.conversation.extend(raw_items)
            if content.strip() and not self._raw_items_have_message_text(raw_items):
                self.conversation.append({"role": "assistant", "content": content})
        else:
            self.conversation.append({"role": "assistant", "content": content})
        self._rejected_response = None
        return content, response

    def generate_and_process_with_tools(
        self,
        function_map: dict[str, Callable[..., Any]],
        tools_schema: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], str, Any]:
        """Generate a response and parse any tool calls returned by the model.

        Unlike v1, ``reasoning_effort`` is NOT stripped when tools are
        attached — the Responses API supports the combination natively.

        Args:
            function_map: Mapping of tool name → callable.  Used for
                schema generation when ``tools_schema`` is not supplied
                and as the DeepSeek fallback's tool registry.
            tools_schema: Optional pre-built tool schema (Chat-Completions
                or Responses shape; flattened automatically).

        Returns:
            ``(function_calls, content, response)`` matching the v1 contract.
        """
        self.conversation = self._foreign_items_to_native_input(self.conversation)
        if self._is_deepseek_reasoning_model():
            return self._generate_with_text_based_tools(function_map)

        chat_tools = self._resolve_openai_tools_schema(function_map, tools_schema)
        responses_tools = [_hoist(tool, "function") for tool in chat_tools]
        kwargs = self._build_request_kwargs(tools=responses_tools)

        content, raw_tool_calls, response, order = self._request_response(kwargs)

        # A call_id names one call of the conversation: a repeated one is
        # refused here, before the caller runs the calls, not by the next
        # request's validation, after they ran.
        seen_call_ids = {
            item.get("call_id")
            for item in self.conversation
            if isinstance(item, dict) and item.get("type") == "function_call"
        }
        for tc in raw_tool_calls:
            if not tc.get("id"):
                raise KISSError(f"Responses API returned function_call without call_id: {tc!r}")
            if not tc.get("name"):
                raise KISSError(f"Responses API returned function_call without name: {tc!r}")
            if tc["id"] in seen_call_ids:
                raise KISSError(
                    f"Responses API returned function_call with a duplicate call_id: {tc!r}"
                )
            seen_call_ids.add(tc["id"])

        function_calls = self._build_function_calls(raw_tool_calls)

        raw_items = self._response_output_items_to_input_items(response)
        if raw_items:
            tool_by_item_id = {tc.get("item_id"): tc for tc in raw_tool_calls if tc.get("item_id")}
            tool_by_call_id = {tc.get("id"): tc for tc in raw_tool_calls if tc.get("id")}
            used_patches: set[int] = set()
            stale_indexes: list[int] = []
            for raw_i, item in enumerate(raw_items):
                if not isinstance(item, dict) or item.get("type") != "function_call":
                    continue
                patch: dict[str, str] | None = tool_by_item_id.get(
                    item.get("id")
                ) or tool_by_call_id.get(item.get("call_id"))
                if patch is None:
                    if not item.get("call_id") and not item.get("name"):
                        for tc_idx, tc in enumerate(raw_tool_calls):
                            if tc_idx in used_patches:
                                continue
                            patch = tc
                            used_patches.add(tc_idx)
                            break
                else:
                    for tc_idx, tc in enumerate(raw_tool_calls):
                        if tc is patch:
                            used_patches.add(tc_idx)
                            break
                if patch is None:
                    if not item.get("call_id") or not item.get("name"):
                        stale_indexes.append(raw_i)
                    continue
                if patch.get("id"):
                    item["call_id"] = patch["id"]
                if patch.get("name"):
                    item["name"] = patch["name"]
                item["arguments"] = patch.get("arguments", "")
                if patch.get("item_id") and not item.get("id"):
                    item["id"] = patch["item_id"]
                if not item.get("call_id") or not item.get("name"):
                    stale_indexes.append(raw_i)
            for raw_i in reversed(stale_indexes):
                del raw_items[raw_i]
            existing_call_ids = {
                item.get("call_id")
                for item in raw_items
                if isinstance(item, dict) and item.get("type") == "function_call"
            }
            # Real ids only: a blank one is shared by every call without one.
            existing_item_ids = {
                item["id"]
                for item in raw_items
                if isinstance(item, dict) and item.get("type") == "function_call" and item.get("id")
            }
            item_output_indexes = order.item_indexes
            combined: list[tuple[int, int, dict[str, Any]]] = []
            used_orders: set[int] = set()
            unknown_raw: list[tuple[int, dict[str, Any]]] = []
            for fallback_i, item in enumerate(raw_items):
                item_id = str(item.get("id", "") or "")
                known_order = item_output_indexes.get(item_id)
                if known_order is None:
                    unknown_raw.append((fallback_i, item))
                else:
                    used_orders.add(known_order)
                    combined.append((known_order, fallback_i, item))
            stream_only_orders_list: list[tuple[int, int, dict[str, Any]]] = []
            for tc_i, tc in enumerate(raw_tool_calls):
                if tc.get("id") in existing_call_ids or tc.get("item_id") in existing_item_ids:
                    continue
                fc_item = self._streamed_call_item(tc)
                item_id = tc.get("item_id", "")
                resolved_order = item_output_indexes.get(item_id)
                if resolved_order is None:
                    resolved_order = int(tc["output_index"])
                stream_only_orders_list.append((resolved_order, len(raw_items) + tc_i, fc_item))
                used_orders.add(resolved_order)
            next_order = 0
            for fallback_i, item in unknown_raw:
                while next_order in used_orders:
                    next_order += 1
                used_orders.add(next_order)
                combined.append((next_order, fallback_i, item))
                next_order += 1
            combined.extend(stream_only_orders_list)
            if content.strip() and not any(
                self._raw_items_have_message_text([entry[2]]) for entry in combined
            ):
                msg_order = order.message_index
                if msg_order is None:
                    msg_order = max(used_orders) + 1 if used_orders else len(raw_items)
                used_orders.add(msg_order)
                combined.append(
                    (
                        msg_order,
                        -1,
                        {"role": "assistant", "content": content},
                    )
                )
            combined.sort(key=lambda entry: (entry[0], entry[1]))
            merged_items: list[dict[str, Any]] = [item for _order, _tie, item in combined]
            self.conversation.extend(merged_items)
        else:
            if content:
                self.conversation.append({"role": "assistant", "content": content})
            for tc in raw_tool_calls:
                self.conversation.append(self._streamed_call_item(tc))
        self._pending_function_calls = [
            {"name": tc.get("name", ""), "call_id": tc.get("id", "")} for tc in raw_tool_calls
        ]
        self._rejected_response = None
        return function_calls, content, response

    def _request_with_tools_prompt(self, tools_prompt: str) -> tuple[str, Any]:
        """Send the input items with *tools_prompt* in the first message.

        Args:
            tools_prompt: The text-based tools prompt.

        Returns:
            A tuple of (content, response).
        """
        items = _conversation_with_tools_prompt(
            self.conversation,
            tools_prompt,
            self._TEXT_PART_TYPE,
            {"role": "user", "content": [self._text_part(tools_prompt)]},
        )
        self._ensure_no_pending_function_calls()
        kwargs = self._shape_responses_kwargs(input_items=items, tools=None)
        content, _tc, response, _order = self._request_response(kwargs)
        return content, response

    def _append_text_based_tool_turn(
        self, content: str, function_calls: list[dict[str, Any]]
    ) -> None:
        """Append the cleaned assistant text and one ``function_call`` item per call.

        Args:
            content: The response without the DeepSeek reasoning block.
            function_calls: The parsed tool calls (may be empty).
        """
        if content.strip():
            self.conversation.append({"role": "assistant", "content": content})
        for fc in function_calls:
            self.conversation.append(
                _function_call_item(fc["id"], fc["name"], json.dumps(fc["arguments"]))
            )
        self._pending_function_calls = [
            {"name": fc["name"], "call_id": fc["id"]} for fc in function_calls
        ]
        self._rejected_response = None

    def add_function_results_to_conversation_and_return(
        self, function_results: list[tuple[str, dict[str, Any]]]
    ) -> None:
        """Append ``function_call_output`` items for each tool result.

        Binary attachments embedded in tool result strings (the
        ``<<KISS_BINARY_ATTACHMENT ...>>`` sentinel) are lifted out of the
        function-call-output text and re-attached to a follow-up user
        message as ``input_image`` / ``input_file`` content parts so the
        model can actually see the bytes.

        Args:
            function_results: ``(function_name, result_dict)`` tuples in
                the same order as the preceding function_call items in
                the conversation.
        """
        # The conversion builds a new list, so a rejected result leaves
        # the original one exactly as it was.  ``BaseException``: a Stop
        # (``KeyboardInterrupt``) landing between the pending-call pop and
        # the output append must restore the queue too, or the resumed
        # run's resubmission of that result is rejected.
        original = self.conversation
        pending_snapshot = list(self._pending_function_calls)
        self.conversation = self._foreign_items_to_native_input(original)
        try:
            self._add_function_results_inner(function_results)
        except BaseException:
            self.conversation = original
            self._pending_function_calls = pending_snapshot
            raise

    def _add_function_results_inner(
        self, function_results: list[tuple[str, dict[str, Any]]]
    ) -> None:
        """Inner mutating implementation guarded by atomic snapshots."""
        fallback_unanswered = (
            self._validate_function_call_conversation(strict=False)
            if not self._pending_function_calls
            else None
        )
        for func_name, result_dict in function_results:
            result_content, attachments = self.tool_result_text_and_attachments(result_dict)
            explicit_call_id = str(result_dict.get("tool_use_id") or "")
            # The pending call is consumed either way, so the bookkeeping
            # that guards the next turn stays correct even when the caller
            # names the id itself.
            matched_call_id = self._consume_pending_call_id(
                func_name, fallback_unanswered, explicit_call_id
            )
            call_id = explicit_call_id or matched_call_id
            self.conversation.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": result_content,
                }
            )
            # The attachments ride in the conversation itself, as sentinel
            # items, not on the model: the user message carrying them can
            # only follow the LAST function_call_output of the turn, and a
            # conversation serialised or handed to another model instance
            # before then must still deliver them.
            for att in attachments:
                self.conversation.append(
                    {
                        "type": "_kiss_pending_tool_result_attachment",
                        "mime_type": att.mime_type,
                        "data": base64.b64encode(att.data).decode("ascii"),
                    }
                )

        sentinel_indexes = [
            i
            for i, item in enumerate(self.conversation)
            if isinstance(item, dict) and item.get("type") == "_kiss_pending_tool_result_attachment"
        ]

        if (
            not self._pending_function_calls
            and not self._validate_function_call_conversation(strict=False)
            and sentinel_indexes
        ):
            sentinel_attachments = [
                Attachment(
                    data=base64.b64decode(str(self.conversation[i].get("data", "") or "")),
                    mime_type=str(self.conversation[i].get("mime_type", "") or ""),
                )
                for i in sentinel_indexes
            ]
            for i in reversed(sentinel_indexes):
                del self.conversation[i]
            message = self._user_message_with_attachments(sentinel_attachments)
            if message is not None:
                self.conversation.append(message)

    def extract_input_output_token_counts_from_response(
        self, response: Any
    ) -> tuple[int, int, int, int, int]:
        """Extract Responses-API token counts.

        The Responses API reports usage as
        ``input_tokens`` / ``output_tokens`` (not ``prompt_tokens`` /
        ``completion_tokens``), with cached tokens under
        ``input_tokens_details.cached_tokens`` and reasoning tokens under
        ``output_tokens_details.reasoning_tokens``.  ``output_tokens``
        already counts reasoning tokens, so we return it as-is for the
        output count.

        Args:
            response: The raw response object.

        Returns:
            ``(input_tokens, output_tokens, cache_read_tokens,
            cache_write_tokens, cache_write_12h_tokens)``.  The writes come
            from ``input_tokens_details.cache_write_tokens``: api.openai.com
            reports it for GPT-5.6-and-later models (free and reported as
            0 for earlier families), and gateways (e.g. OpenRouter
            Anthropic passthrough) report it for their cache-write-billing
            upstreams.  Its ``cache_write_tokens_details.ttl_12h_tokens``
            share (a ``prompt_cache_options.ttl="12h"`` request) bills at
            2.5x input instead of the 30-minute 1.25x, so it is returned
            separately in the long-lifetime write slot.
        """
        usage = _get_attr_or_key(response, "usage")
        if usage is None:
            return 0, 0, 0, 0, 0
        input_tokens = int(_get_attr_or_key(usage, "input_tokens", 0) or 0)
        output_tokens = int(_get_attr_or_key(usage, "output_tokens", 0) or 0)
        cached_tokens = 0
        cache_write_tokens = 0
        cache_write_12h_tokens = 0
        details = _get_attr_or_key(usage, "input_tokens_details")
        if details is not None:
            cached_tokens = int(_get_attr_or_key(details, "cached_tokens", 0) or 0)
            cache_write_tokens = int(_get_attr_or_key(details, "cache_write_tokens", 0) or 0)
            write_details = _get_attr_or_key(details, "cache_write_tokens_details")
            if write_details is not None:
                cache_write_12h_tokens = min(
                    cache_write_tokens,
                    int(_get_attr_or_key(write_details, "ttl_12h_tokens", 0) or 0),
                )
        return (
            max(0, input_tokens - cached_tokens - cache_write_tokens),
            output_tokens,
            cached_tokens,
            cache_write_tokens - cache_write_12h_tokens,
            cache_write_12h_tokens,
        )
