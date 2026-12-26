# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the Anthropic API does with a request where the cost of a session depends on it.

Four behaviours of the provider, computed from requests recorded by
the local stand-in (:mod:`kiss.tests.core.local_anthropic_server`):

* The prompt cache (:class:`PromptCache`): a request reads the longest
  prefix an earlier request left at one of its breakpoints and writes the
  rest, so the usage a session is billed follows from the bytes it sends.
  An entry lives five minutes, or the hour its breakpoint asked for, from
  the last request that wrote or read it, and the two kinds of write are
  reported apart.
* The breakpoints a request may carry (:func:`cache_control_error`), as
  the API answered them on 2026-12-06, and the models Amazon Bedrock
  documents as taking a one-hour lifetime.  The answers of that day
  (``claude-haiku-5-5``) are the files this module names as
  ``evidence/FA/...`` and ``evidence/OA/...``, in
  ``reports/2026-12-06-prompt-cache-levers/evidence.tar.gz``.
* Thinking bound to its conversation (:func:`signatures`,
  :func:`stale_thinking`): Claude 5.1 and later sign each thinking block
  over the system prompt, the tools and the messages before it, and
  Claude Fable 5.2 answers 400 to a request that sends one back after
  any of those changed (measured on 2026-11-11 by stubbing the first
  tool result of a three-call loop).
* The server-side ``clear_tool_uses`` edit (:func:`clear_tool_uses`),
  applied as the provider applied it on 2026-11-11: in bulk and with a
  boundary that holds between two clears, except that on some calls it
  stopped one result short (229 of the 311 moves recorded that day).

The size of a prompt is counted at :data:`CHARS_PER_TOKEN`, the provider's
measured rate, so a size the agent estimates from a text's length can be
checked against what the provider bills for it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from typing import Any

CHARS_PER_TOKEN = 2.5
"""Characters of a block per token: on the 16,628 Claude Fable 5.2 steps of 2,000 characters or
more recorded from 2026-11-11 to 11-13 the context grew by a token per 2.52 characters of output."""
LOOKBACK_BLOCKS = 20
"""Blocks before a breakpoint among which the provider looks for a cached prefix."""
LIFETIMES = {"5m": 300.0, "1h": 3600.0}
"""Seconds an entry lives after the last request that wrote or read it, by the ``ttl`` of the
breakpoint that wrote it."""
MAX_BREAKPOINTS = 4
MIN_CACHEABLE_TOKENS = {
    "claude-opus-4-5": 4096, "claude-opus-4-6": 4096, "claude-haiku-4-5": 4096,
    "claude-opus-4-7": 2048,
    "claude-fable-5": 512, "claude-mythos-5": 512, "claude-opus-5": 512, "claude-sonnet-5-5": 512,
    "claude-haiku-5-5": 512,
}
"""The shortest prefix a breakpoint caches, in tokens, by the start of the model's name; 1,024
for a model not listed (platform.claude.com/docs/en/build-with-claude/prompt-caching, "Cache
limitations", read on 2026-12-06).  Bedrock's table lists the same sizes for its models, except
4,096 for Claude Opus 4.7."""
BEDROCK_ONE_HOUR_MODELS = (
    "claude-fable-5", "claude-mythos-5", "claude-opus-4-5", "claude-opus-4-6", "claude-opus-4-7",
    "claude-opus-4-8", "claude-opus-5", "claude-sonnet-4-6", "claude-sonnet-5", "claude-haiku-4-5",
    "claude-haiku-5-5",
)
"""The Claude models (by the start of their name) whose row in Bedrock's prompt-caching table
lists "5 minutes, 1 hour" (docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html,
read on 2026-12-06); for the others it says a ``ttl`` can be a ValidationException."""
THINKING_TYPES = ("thinking", "redacted_thinking")
PREFIX_CHECKED_MODELS = (
    "claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-1", "claude-mythos-5-2",
    "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
)
"""The models Anthropic documents as checking the prefix of a thinking block."""
CLEARED_RESULT = "[Old tool result content cleared]"
SHORT_BOUNDARY_PERIOD = 5
"""Every this many calls the provider's cleared set is one result short."""


def _content(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message["content"]
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def _unmarked(block: dict[str, Any]) -> dict[str, Any]:
    """Return *block* without its cache breakpoints, which are not part of what the model reads.

    That is the block's own and those of the blocks inside it (:func:`_nested`).
    """
    unmarked = {k: v for k, v in block.items() if k != "cache_control"}
    name, inside = _nested(block)
    if name == "tool_result.content":
        unmarked["content"] = [_unmarked(inner) for inner in inside]
    elif name:
        unmarked["source"] = {**block["source"], "content": [_unmarked(inner) for inner in inside]}
    return unmarked


def _text(block: dict[str, Any]) -> str:
    return json.dumps(_unmarked(block), sort_keys=True)


def prompt_blocks(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the blocks of *request* in the order the cache reads them: tools, system, messages."""
    system = request.get("system") or []
    if isinstance(system, str):
        system = [{"type": "text", "text": system}]
    blocks = [*(request.get("tools") or []), *system]
    for message in request["messages"]:
        blocks.extend({"role": message["role"], **block} for block in _content(message))
    return blocks


def _cached_texts(request: dict[str, Any]) -> list[tuple[str, str]]:
    """Return the text of each block of *request* and the separator the cache reads after it.

    The provider joins two blocks of a system prompt with a separator
    that belongs to the first, so the prefix that ends at a system block
    is one entry while another system block follows it and another when
    it is the last.  ``evidence/FA/mixed_ttl2.json``: a block written as
    the only one (4,232 tokens) was written again once a second followed
    it (``now_first``: 0 read, 4,233 written), and a request with a
    third block between the two read those 4,233.
    ``evidence/OA/probes.json`` groups L, F and K: neither form reads the
    other, each reads itself.  The separator's one token is not counted
    in a prompt's size (:func:`prompt_tokens`).
    """
    system = request.get("system")
    tools = len(request.get("tools") or [])
    joined = range(tools, tools + len(system) - 1) if isinstance(system, list) else range(0)
    return [
        (_text(block), "\n" * (index in joined))
        for index, block in enumerate(prompt_blocks(request))
    ]


def prompt_tokens(request: dict[str, Any]) -> int:
    """Return the size of *request*'s prompt, at :data:`CHARS_PER_TOKEN` characters a token."""
    return sum(int(len(_text(block)) / CHARS_PER_TOKEN) for block in prompt_blocks(request))


def _lifetime(cache_control: dict[str, Any]) -> str:
    """Return the lifetime a ``cache_control`` value asks for: ``"5m"`` unless it names another."""
    return str(cache_control.get("ttl", "5m"))


def _nested(block: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Return the blocks inside *block* that may carry its breakpoint, and the provider's name."""
    source = block.get("source")
    if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
        return "tool_result.content", block["content"]
    if isinstance(source, dict) and isinstance(source.get("content"), list):
        return "document.source.content", source["content"]
    return "", []


def _breakpoint(path: str, block: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Return the breakpoint of *block* and the provider's error for one inside it.

    A ``cache_control`` that is ``null`` is none.  One on the last block
    of a tool result's content or of a document's content source is the
    breakpoint of the block that holds it (it is counted, ordered and
    matched against the automatic one as that block's), unless that block
    has one of its own; on any other block inside it is refused.  One
    inside a search result is not read.  ``evidence/OA/probes.json`` to
    ``probes6.json``.
    """
    own = block.get("cache_control")
    name, inside = _nested(block)
    for index, inner in enumerate(inside):
        at = f"{path}.{name}.{index}"
        nested, error = _breakpoint(at, inner)
        if error is None and nested is not None and (index < len(inside) - 1 or own is not None):
            error = (
                f"{at}.cache_control: cache_control may not be specified within `{name}`. "
                f"Instead, place it directly on `{name.split('.')[0]}`"
            )
        if error is not None:
            return None, error
        own = nested if own is None else own
    return own, None


def _min_cacheable_tokens(request: dict[str, Any]) -> int:
    """Return the size of the shortest prefix the model of *request* caches on its platform."""
    model = str(request.get("model", ""))
    if request.get("_bedrock") and model.startswith("claude-opus-4-7"):
        return 4096
    return next(
        (size for name, size in MIN_CACHEABLE_TOKENS.items() if model.startswith(name)), 1024
    )


class PromptCache:
    """The prompt cache of an account: the prefixes earlier requests left at their breakpoints.

    An entry lives :data:`LIFETIMES` seconds from the last request that
    wrote or read it.  :attr:`now` is the provider's clock in seconds,
    which a test moves to let entries expire.
    """

    def __init__(self) -> None:
        self.entries: dict[str, tuple[float, float]] = {}
        """A stored prefix's lifetime and the time it was last written or read, by its digest."""
        self.now = 0.0
        self.lock = threading.Lock()
        """Serializes :meth:`usage`, which sessions sharing the cache call from their threads."""

    def usage(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the usage the provider reports for *request*, and store its prefixes.

        A breakpoint is a block that carries ``cache_control``
        (:func:`_breakpoint`) or, under the top-level ``cache_control``
        (automatic caching), the last block.  The prefix that ends at a
        block is the text up to it with its separators
        (:func:`_cached_texts`).  One whose prefix is shorter than the
        model's minimum (:data:`MIN_CACHEABLE_TOKENS`) is passed over, as
        the provider documents: nothing is cached there and the request
        is no error.
        Each breakpoint reads the longest live prefix that ends within
        :data:`LOOKBACK_BLOCKS` blocks of it, which restarts that entry's
        lifetime (the one it was written with, whatever the breakpoint
        asks for now), and stores its own prefix when that is not the one
        read.  An entry kept five minutes is not read in front of a
        one-hour breakpoint that finds no entry of its own: on 2026-12-06
        ``claude-haiku-5-5`` read a prefix it had kept for five minutes
        when the next block carried a five-minute breakpoint and wrote it
        again, for an hour, when that block carried a one-hour one.  The
        request is billed a read up to the longest prefix read, a one-hour
        write from there to its last one-hour breakpoint, a five-minute
        write from there to its last breakpoint, and the full price for
        what follows.

        An entry is read only by requests to the model and platform that
        wrote it.

        Args:
            request: The request body as the model reads it.
        """
        with self.lock:
            return self._usage(request, self.now)

    def _usage(self, request: dict[str, Any], now: float) -> dict[str, Any]:
        """Do :meth:`usage` at the time *now*, with :attr:`lock` held."""
        partition = [bool(request.get("_bedrock")), str(request.get("model", ""))]
        digest = hashlib.sha256(json.dumps(partition).encode())
        prefixes: list[tuple[str, int]] = []
        tokens = 0
        for text, separator in _cached_texts(request):
            digest.update((text + separator).encode())
            tokens += int(len(text) / CHARS_PER_TOKEN)
            prefixes.append((digest.hexdigest(), tokens))
        marked = [_breakpoint("", block)[0] for block in prompt_blocks(request)]
        points = [(index, _lifetime(mark)) for index, mark in enumerate(marked) if mark is not None]
        if request.get("cache_control") is not None and marked:
            points.append((len(marked) - 1, _lifetime(request["cache_control"])))
        minimum = _min_cacheable_tokens(request)
        points = [(point, ttl) for point, ttl in points if prefixes[point][1] >= minimum]
        live = {
            key: lifetime for key, (lifetime, touched) in self.entries.items()
            if now - touched < lifetime
        }
        hour_miss = max(
            (point for point, ttl in points if ttl == "1h" and prefixes[point][0] not in live),
            default=-1,
        )
        readable = [
            key in live and (index > hour_miss or live[key] == LIFETIMES["1h"])
            for index, (key, _tokens) in enumerate(prefixes)
        ]
        read = 0
        for point, ttl in points:
            window = range(point, max(-1, point - LOOKBACK_BLOCKS), -1)
            hit = next((index for index in window if readable[index]), None)
            if hit is not None:
                read = max(read, prefixes[hit][1])
                self.entries[prefixes[hit][0]] = (live[prefixes[hit][0]], now)
            if hit != point:
                self.entries[prefixes[point][0]] = (LIFETIMES[ttl], now)
        cached = max((prefixes[point][1] for point, _ttl in points), default=0)
        hour = max((prefixes[point][1] for point, ttl in points if ttl == "1h"), default=0)
        return {
            "input_tokens": tokens - cached,
            "output_tokens": 1,
            "cache_read_input_tokens": read,
            "cache_creation_input_tokens": cached - read,
            "cache_creation": {
                "ephemeral_5m_input_tokens": cached - max(read, hour),
                "ephemeral_1h_input_tokens": max(0, hour - read),
            },
        }


def cache_control_error(request: dict[str, Any]) -> str | None:
    """Return the provider's error for the cache breakpoints of *request*, or ``None``.

    The Anthropic API's rules and wording, as it answered on 2026-12-06
    (``claude-haiku-5-5``, ``evidence/FA/rules.json``): a request
    carries at most :data:`MAX_BREAKPOINTS`, the automatic one of a
    top-level ``cache_control`` included (also where the last block
    carries one of its own); the automatic one sits on the last block
    and has the lifetime of a breakpoint that block carries itself; and
    no one-hour breakpoint follows a five-minute one in the order the
    cache reads them (tools, system, messages).  Which block a
    breakpoint belongs to, and where one is refused, is
    :func:`_breakpoint`'s.  A Bedrock request has no top-level
    ``cache_control`` and may name a ``ttl`` only for the
    :data:`BEDROCK_ONE_HOUR_MODELS`; the wording of those two errors is
    this module's own, Bedrock's was not recorded.  The first is the
    stricter of two readings, neither measured: Anthropic's page says
    ``bedrock-runtime`` answers 400 to the field, Bedrock's says nine of
    its Claude models take it in an InvokeModel body.  A system text
    block of white space alone is refused as well, with or without a
    breakpoint (``evidence/OA/probes.json``, ``N1/blank_system_block``).
    """
    on_bedrock = request.get("_bedrock")
    if on_bedrock and "cache_control" in request:
        return "cache_control: InvokeModel has no automatic caching (ValidationException)."
    system = request.get("system")
    places = [(f"tools.{at}", tool) for at, tool in enumerate(request.get("tools") or [])]
    if isinstance(system, list):
        for block in system:
            text = block.get("text") if isinstance(block, dict) else None
            if isinstance(text, str) and not text.strip():
                return "system: text content blocks must contain non-whitespace text"
        places += [(f"system.{at}", block) for at, block in enumerate(system)]
    places += [
        (f"messages.{at}.content.{position}", block)
        for at, message in enumerate(request["messages"])
        for position, block in enumerate(_content(message))
    ]
    markers: list[tuple[str, dict[str, Any]]] = []
    target = None
    for path, block in places:
        target, error = _breakpoint(path, block)
        if error is not None:
            return error
        if target is not None:
            markers.append((f"{path}.cache_control.ttl", target))
    top_level = request.get("cache_control")
    if top_level is not None:
        markers.append(("cache_control", top_level))
    if len(markers) > MAX_BREAKPOINTS:
        return (
            f"A maximum of {MAX_BREAKPOINTS} blocks with cache_control may be provided. "
            f"Found {len(markers)}."
        )
    if top_level is not None and target is not None:
        automatic, own = _lifetime(top_level), _lifetime(target)
        if automatic != own:
            return (
                f"Top-level cache_control has ttl='{automatic}' but the target block already "
                f"has cache_control with ttl='{own}'. When both are specified on the same "
                "block, they must have matching TTLs."
            )
    lifetimes: list[str] = []
    for path, cache_control in markers:
        if _lifetime(cache_control) not in LIFETIMES:
            return f"{path}: Input should be '5m' or '1h'"
        if (
            on_bedrock and "ttl" in cache_control
            and not request["model"].startswith(BEDROCK_ONE_HOUR_MODELS)
        ):
            return f"{path}: this model does not support a cache lifetime (ValidationException)."
        if _lifetime(cache_control) == "1h" and "5m" in lifetimes:
            return (
                f"{path}: a ttl='1h' cache_control block must not come after a ttl='5m' "
                "cache_control block. Note that blocks are processed in the following order: "
                "`tools`, `system`, `messages`."
            )
        lifetimes.append(_lifetime(cache_control))
    return None


def signatures(request: dict[str, Any]) -> list[str]:
    """Return the signature of a thinking block at each message position of *request*.

    Entry ``i`` is a digest of the system prompt, the tools and the
    messages before message ``i``, their thinking blocks left out (a block
    is not bound to earlier thinking) and their cache breakpoints too (on
    Bedrock the conversation's moves to the last block with every
    request); the last entry is the one the reply to *request* gets.
    """
    system = request.get("system")
    if isinstance(system, list):
        system = [_unmarked(block) for block in system]
    tools = [_unmarked(tool) for tool in request.get("tools") or []]
    digest = hashlib.sha256(json.dumps([system, tools], sort_keys=True).encode())
    marks = [digest.hexdigest()]
    for message in request["messages"]:
        kept = [
            _unmarked(block) for block in _content(message)
            if block.get("type") not in THINKING_TYPES
        ]
        digest.update(json.dumps([message["role"], kept], sort_keys=True).encode())
        marks.append(digest.hexdigest())
    return marks


def stale_thinking(request: dict[str, Any]) -> str | None:
    """Return the provider's error for the first thinking block bound to a different conversation.

    ``None`` when every thinking block of *request* still follows the
    messages it was written after, or when the model is not one of the
    :data:`PREFIX_CHECKED_MODELS`.
    """
    if not request["model"].startswith(PREFIX_CHECKED_MODELS):
        return None
    marks = signatures(request)
    for index, message in enumerate(request["messages"]):
        if message["role"] != "assistant":
            continue
        for position, block in enumerate(_content(message)):
            if block.get("type") == "thinking" and block.get("signature") != marks[index]:
                return (
                    f"messages.{index}.content.{position}: Invalid `signature` in `thinking` "
                    "block. The block is bound to a different conversation. Remove the block, "
                    "or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\"."
                )
    return None


def _cleared_by_rule(request: dict[str, Any], edit: dict[str, Any]) -> int:
    """Return how many of the oldest tool results the ``clear_tool_uses`` *edit* clears.

    The rule replayed over the conversation as it grew: once the context,
    less what is already cleared, passes the trigger, every result but the
    last ``keep`` goes, provided that removes ``clear_at_least`` tokens.
    The count depends on the request alone, so it holds between two clears.
    """
    keep = edit["keep"]["value"]
    at_least = edit.get("clear_at_least", {}).get("value", 0)
    sizes: list[int] = []
    context = cleared = 0
    for block in prompt_blocks(request):
        size = int(len(_text(block)) / CHARS_PER_TOKEN)
        context += size
        if block.get("type") != "tool_result":
            continue
        sizes.append(size)
        oldest = len(sizes) - keep
        freed = sum(sizes[cleared:max(cleared, oldest)])
        if oldest > cleared and context > edit["trigger"]["value"] and freed >= at_least:
            context -= freed
            cleared = oldest
    return cleared


def clear_tool_uses(
    request: dict[str, Any], calls: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply the ``clear_tool_uses`` edit of *request* as the provider did on 2026-11-11.

    Args:
        request: The request body the client sent.
        calls: How many requests the session has made, this one included;
            on every :data:`SHORT_BOUNDARY_PERIOD`-th the cleared set is
            one result short of the rule's.

    Returns:
        The request the model reads (*request* itself when nothing is
        cleared) and the ``applied_edits`` the response reports.
    """
    edits = (request.get("context_management") or {}).get("edits") or []
    edit = next((e for e in edits if e["type"] == "clear_tool_uses_20250919"), None)
    count = _cleared_by_rule(request, edit) if edit else 0
    if count and calls % SHORT_BOUNDARY_PERIOD == 0:
        count -= 1
    if not count:
        return request, []
    edited = copy.deepcopy(request)
    results = [block for message in edited["messages"] for block in _content(message)
               if block.get("type") == "tool_result"]
    for block in results[:count]:
        block["content"] = CLEARED_RESULT
    return edited, [{
        "type": "clear_tool_uses_20250919",
        "cleared_tool_uses": count,
        "cleared_input_tokens": prompt_tokens(request) - prompt_tokens(edited),
    }]
