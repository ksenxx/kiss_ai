# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The provider's behaviours the local stand-in replays (:mod:`local_anthropic_provider`).

The functions are driven with requests as the stand-in records them (the
body the SDK sends and, on one sent to Bedrock, the stand-in's ``_bedrock``);
the agent-level effects of the same rules are in
``core/models/test_anthropic_cache_levers.py``.
"""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from kiss.tests.core import local_anthropic_provider as provider

MODEL = "claude-haiku-5-5"
MARK = {"type": "ephemeral"}


def _marked(model: str = MODEL, **extra: Any) -> dict[str, Any]:
    """A request of one user block long enough to cache, carrying a breakpoint."""
    block = {"type": "text", "text": "x" * 6000, "cache_control": MARK}
    return {"model": model, "messages": [{"role": "user", "content": [block]}], **extra}


def _with_tool_result(inside: bool) -> dict[str, Any]:
    """A request ending in a long tool result, its breakpoint on the result or *inside* it."""
    content: list[dict[str, Any]] = [{"type": "text", "text": "r" * 6000}]
    result: dict[str, Any] = {"type": "tool_result", "tool_use_id": "toolu_1", "content": content}
    (content[-1] if inside else result)["cache_control"] = MARK
    call = {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {}}
    return {"model": MODEL, "messages": [
        {"role": "user", "content": "Read it."},
        {"role": "assistant", "content": [call]},
        {"role": "user", "content": [result]},
    ]}


def _bill_together(barrier: threading.Barrier, cache: provider.PromptCache,
                   request: dict[str, Any]) -> dict[str, Any]:
    barrier.wait(10)
    return cache.usage(request)


def test_sessions_sharing_one_cache_write_a_prefix_once() -> None:
    cache = provider.PromptCache()
    # An account with many entries, so a request takes long to look them over.
    cache.entries.update({f"{n:064x}": (300.0, 0.0) for n in range(25_000)})
    request, barrier = _marked(), threading.Barrier(8)
    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(8) as pool:
            usages = list(pool.map(_bill_together, [barrier] * 8, [cache] * 8, [request] * 8,
                                   timeout=60))
    finally:
        sys.setswitchinterval(switch)
    written = sorted(usage["cache_creation_input_tokens"] for usage in usages)
    read = sorted(usage["cache_read_input_tokens"] for usage in usages)
    assert written[-1] > 0 and written[:-1] == [0] * 7
    assert read == [0] + [written[-1]] * 7


def test_a_breakpoint_inside_a_tool_result_is_the_results_own() -> None:
    outside, inside = _with_tool_result(inside=False), _with_tool_result(inside=True)
    assert provider.cache_control_error(outside) is None
    assert provider.cache_control_error(inside) is None
    assert provider.prompt_tokens(inside) == provider.prompt_tokens(outside)
    assert provider.signatures(inside) == provider.signatures(outside)
    cache = provider.PromptCache()
    written = cache.usage(outside)["cache_creation_input_tokens"]
    again = cache.usage(inside)
    assert written > 0
    assert (again["cache_read_input_tokens"], again["cache_creation_input_tokens"]) == (written, 0)


def test_a_prefix_is_read_only_by_the_model_and_platform_that_wrote_it() -> None:
    cache = provider.PromptCache()
    written = cache.usage(_marked())["cache_creation_input_tokens"]
    assert cache.usage(_marked())["cache_read_input_tokens"] == written
    assert cache.usage(_marked("claude-sonnet-5-5"))["cache_read_input_tokens"] == 0
    on_bedrock = _marked(_bedrock=True)
    assert cache.usage(on_bedrock)["cache_read_input_tokens"] == 0


def test_a_lifetime_the_provider_does_not_offer_is_refused() -> None:
    request = _marked()
    request["messages"][0]["content"][0]["cache_control"] = {"type": "ephemeral", "ttl": "3h"}
    error = provider.cache_control_error(request)
    assert error is not None and "messages.0.content.0.cache_control.ttl" in error
    assert provider.cache_control_error(_marked(cache_control={**MARK, "ttl": "2m"})) is not None
