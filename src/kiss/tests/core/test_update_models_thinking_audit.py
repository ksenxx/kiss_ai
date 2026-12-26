# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Cross-vendor regression audit for reasoning-effort alias generation.

Core-only tests (depending only on ``kiss.core``) moved here from
``kiss.tests.scripts.test_update_models_thinking_audit``; the non-core tests
remain there.

The scripted endpoint speaks both OpenAI-compatible transports: aliases whose
catalog entry carries ``use_responses_api: true`` (live-verified by
``scripts/update_responses_api_support``) stream from ``/v1/responses``, the
rest get a plain ``/v1/chat/completions`` JSON completion.  Effort assertions
are therefore shape-aware — ``reasoning.effort`` on the v2 wire,
``reasoning_effort`` on v1 — so a catalog refresh flipping an alias's
transport does not invalidate the audit.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest

from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
)

_REPLY = "hello"


def _v1_completion(model_id: str) -> dict:
    """Build a minimal successful Chat Completions body echoing ``model_id``."""
    return {
        "id": "cmpl-wire",
        "object": "chat.completion",
        "created": 0,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": _REPLY},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 1,
            "total_tokens": 4,
        },
    }


def _v2_response(model_id: str) -> dict:
    """Build a minimal successful non-streaming ``/v1/responses`` body."""
    return {
        "id": "resp_wire",
        "object": "response",
        "created_at": 0,
        "model": model_id,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": _REPLY, "annotations": []}
                ],
            }
        ],
        "usage": {
            "input_tokens": 3,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 1,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 4,
        },
    }


def _responder(request: Request) -> Reply:
    """Answer ``/responses`` with a v2 body, anything else with v1 JSON."""
    model_id = request.body.get("model", "")
    if request.path.endswith("/responses"):
        return Reply(json_body=_v2_response(model_id))
    return Reply(json_body=_v1_completion(model_id))


@pytest.fixture
def effort_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[ScriptedOpenAIServer]:
    """Route the openrouter vendor at an in-process emulator."""
    import dataclasses

    from kiss.core import config as config_module
    from kiss.core.models import model_info

    with ScriptedOpenAIServer(_responder) as server:
        providers = tuple(
            dataclasses.replace(p, base_url=server.base_url)
            if p.name == "openrouter"
            else p
            for p in model_info.OPENAI_COMPATIBLE_PROVIDERS
        )
        monkeypatch.setattr(model_info, "OPENAI_COMPATIBLE_PROVIDERS", providers)
        monkeypatch.setattr(
            config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", "test-key", raising=False
        )
        yield server


def _generate_and_capture(server: ScriptedOpenAIServer, alias: str) -> Request:
    """Run a real ``generate()`` through ``alias`` and return the wire request."""
    from kiss.core.models.model_info import model as create_model

    m = create_model(alias)
    m.initialize("Say hello in one word.")
    text, _ = m.generate()
    assert text.strip() == _REPLY
    requests = server.requests
    assert len(requests) == 1, (
        f"Exactly one request expected for {alias}; got {len(requests)}"
    )
    return requests[0]


def _wire_effort(request: Request) -> str:
    """Return the reasoning effort as it appeared on the wire.

    The v2 Responses transport nests it as ``reasoning.effort``; the v1
    Chat Completions transport sends a flat ``reasoning_effort``.
    """
    if request.path.endswith("/responses"):
        reasoning = request.body.get("reasoning") or {}
        return str(reasoning.get("effort", ""))
    return str(request.body.get("reasoning_effort", ""))


@pytest.mark.parametrize(
    ("alias", "api_model", "effort"),
    [
        pytest.param("openrouter/x-ai/grok-4.5-high", "x-ai/grok-4.5", "high", id="grok-4.5-high"),
        pytest.param("openrouter/z-ai/glm-5.2-max", "z-ai/glm-5.2", "max", id="glm-5.2-max"),
        pytest.param(
            "openrouter/openai/gpt-oss-20b-low", "openai/gpt-oss-20b", "low", id="gpt-oss-20b-low"
        ),
    ],
)
def test_alias_puts_base_model_and_effort_on_the_wire(
    effort_wire: ScriptedOpenAIServer, alias: str, api_model: str, effort: str
) -> None:
    """Each new family's alias sends its base model and its reasoning effort."""
    req = _generate_and_capture(effort_wire, alias)
    assert req.body["model"] == api_model, "Wire id must be the base model"
    assert _wire_effort(req) == effort
