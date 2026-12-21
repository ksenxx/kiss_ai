# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``run_speed: "fast"``: a run asks its provider for the faster serving of the same model.

Real agents run against scripted endpoints, and the tests read what was
sent: the Anthropic API's stand-in
(:mod:`kiss.tests.core.local_anthropic_server`) for the ``speed`` of each
Messages request, and a scripted OpenAI-compatible server that is the HTTP
proxy of the environment, so that it receives what an adapter sends to
``openrouter.ai`` (as in ``test_openai_cache_levers``), for the
``service_tier``.
"""

from __future__ import annotations

from enum import Enum
from functools import partial
from typing import Any

import pytest

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError, StepLimitExceededError
from kiss.core.models import anthropic_model, model_families
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.models.openai_sse_harness import ScriptedOpenAIServer
from kiss.tests.core.models.test_bedrock_claude import _OPUS, _bedrock_server, _set_aws
from kiss.tests.core.models.test_openai_cache_levers import (
    CLAUDE,
    CUSTOM,
    OPENROUTER,
    _routed_to,
)
from kiss.tests.core.models.test_openrouter_reported_cost import _OPENROUTER_MODEL, _finish_reply

_NOTE = anthropic_server.tool_use_message("note", {"text": "plain"}, 1000, "toolu_1")
_FINISH = anthropic_server.tool_use_message("finish", {"result": "<p>done</p>"}, 1100, "toolu_2")
_FAST = {"run_speed": "fast"}


class _ModelId(str, Enum):  # noqa: UP042
    """A model id of OpenRouter's as a caller's code may hold it.

    No ``StrEnum``: ``str()`` of a member is its name, while a request carries its value.
    """

    OPUS = "anthropic/claude-opus-5.5"


def note(text: str) -> str:
    """Record a note.

    Args:
        text: The note.

    Returns:
        A confirmation.
    """
    return "noted " + text


@pytest.fixture(autouse=True)
def _no_model_refused_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts with no model known to lack a fast mode, and leaves none behind."""
    monkeypatch.setattr(anthropic_model, "_NO_FAST_MODE", set())


def _run(monkeypatch: pytest.MonkeyPatch, url: str, model_config: dict[str, Any]) -> KISSAgent:
    """Run a real agent that takes a note and finishes, on the scripted Anthropic API at *url*."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
    # The run stays on its model whatever providers this machine has keys for.
    monkeypatch.setenv(model_families.PIN_TASK_MODEL_ENV, "1")
    agent = KISSAgent("run-speed")
    agent.run(
        model_name=anthropic_server.MODEL, prompt_template="Take a note, then finish.",
        tools=[note], max_steps=4, max_budget=50.0, verbose=False, model_config=model_config,
    )
    return agent


def _speeds(requests: list[dict[str, Any]]) -> list[Any]:
    """The ``speed`` of each step's request, ``None`` where it names none."""
    return [request.get("speed") for request in requests if request.get("stream")]


@pytest.mark.parametrize(
    ("model_config", "speed"),
    [
        (_FAST, "fast"),
        ({}, None),
        # A caller who names a speed himself keeps his request.
        ({**_FAST, "extra_body": {"speed": "standard"}}, "standard"),
    ],
)
def test_every_step_asks_the_anthropic_api_for_fast_mode(
    monkeypatch: pytest.MonkeyPatch, model_config: dict[str, Any], speed: str | None
) -> None:
    """The flag becomes the API's ``speed`` and is itself never sent."""
    with anthropic_server.serve([_NOTE, _FINISH]) as (url, requests):
        _run(monkeypatch, url, model_config)
    assert _speeds(requests) == [speed, speed]
    assert "run_speed" not in str(requests)


@pytest.mark.parametrize(
    "failed",
    [
        {"error": "fast mode is over capacity", "status": 429},
        {"error": "overloaded", "status": 529},
        {"drop": True},  # the connection ends with no reply
        {"silent": True},  # a reply with no event in it
    ],
)
def test_a_fast_request_that_fails_for_now_is_sent_again_at_standard_speed(
    monkeypatch: pytest.MonkeyPatch, failed: dict[str, Any]
) -> None:
    """Whatever fails the fast request before its answer begins, that request alone falls back."""
    with anthropic_server.serve([failed, _NOTE, _FINISH]) as (url, requests):
        _run(monkeypatch, url, _FAST)
    # The failed request (sent once, with no retry of the SDK's), the
    # same request at standard speed, and the next step, which asks again.
    assert _speeds(requests) == ["fast", None, "fast"]
    fast, standard = requests[0], requests[1]
    assert {key: value for key, value in fast.items() if key != "speed"} == standard
    assert anthropic_model._NO_FAST_MODE == set()


def test_a_fast_answer_that_breaks_off_is_billed_and_asked_again_by_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the answer has begun, its failure is the call's own, as without the flag."""
    broken = {**_NOTE, "error": "Overloaded", "begun": True}
    with anthropic_server.serve([broken, _NOTE, _FINISH]) as (url, requests):
        agent = _run(monkeypatch, url, _FAST)
    # No standard request follows the broken answer: the agent bills its start
    # (the prompt and one output token) and asks again, at the run's speed.
    assert _speeds(requests) == ["fast", "fast", "fast"]
    assert agent.total_tokens_used == (1000 + 1) + (1000 + 30) + (1100 + 30)


@pytest.mark.parametrize(
    "refused",
    [
        # What Haiku and Sonnet answer.
        {"error": f"'{anthropic_server.MODEL}' does not support the `speed` parameter"},
        {"error": "fast mode is not enabled for this organization", "status": 403},
    ],
)
def test_a_model_refused_fast_mode_is_asked_once(
    monkeypatch: pytest.MonkeyPatch, refused: dict[str, Any]
) -> None:
    """A refusal of the speed alone (the same request is then taken) ends the asking."""
    with anthropic_server.serve([refused, _NOTE, _FINISH]) as (url, requests):
        _run(monkeypatch, url, _FAST)
        _run(monkeypatch, url, _FAST)  # another run of the process
    assert _speeds(requests) == ["fast", None, None, None]
    assert anthropic_model._NO_FAST_MODE == {anthropic_server.MODEL}


def test_a_request_refused_at_either_speed_is_the_run_s_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request the API takes at no speed fails as without the flag, and the model keeps asking."""
    with anthropic_server.serve([{"error": "messages: roles must alternate"}]) as (url, requests):
        with pytest.raises(KISSError, match="roles must alternate"):
            _run(monkeypatch, url, _FAST)
    speeds = _speeds(requests)
    assert speeds[:2] == ["fast", None] and speeds == speeds[:2] * (len(speeds) // 2)
    assert anthropic_model._NO_FAST_MODE == set()


def test_bedrock_is_asked_for_no_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bedrock has no fast mode and rejects request fields it does not know.

    The scripted Bedrock endpoint answers with text and no tool call, so the one step the
    run is given ends it; its request is what the test reads.
    """
    _set_aws(monkeypatch, AWS_BEARER_TOKEN_BEDROCK="bearer-token")
    with _bedrock_server() as server:
        monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", server.base_url)
        with pytest.raises(StepLimitExceededError):
            KISSAgent("bedrock-speed").run(
                model_name=_OPUS, prompt_template="Say ok.", tools=[note], max_steps=1,
                max_budget=50.0, verbose=False, model_config=_FAST,
            )
        assert ["speed" in request for request in server.requests] == [False]


@pytest.mark.parametrize(
    ("model", "base_url", "model_config", "tier"),
    [
        (CLAUDE, OPENROUTER, {**_FAST, "use_responses_api": True}, "fast"),
        (CLAUDE, OPENROUTER, {**_FAST, "use_responses_api": False}, "fast"),
        (CLAUDE, OPENROUTER, {**_FAST, "service_tier": "flex"}, "flex"),  # the caller's own
        (CLAUDE, OPENROUTER, {}, None),
        (CLAUDE, CUSTOM, _FAST, None),  # another endpoint is asked for no tier
        (_OPENROUTER_MODEL, OPENROUTER, _FAST, None),  # nor is another model family
        # A Claude model that is no catalog entry, named by the id OpenRouter knows it by.
        ("~anthropic/claude-opus-latest", OPENROUTER, _FAST, "fast"),
        # The caller's extra_body is merged into the request last: its tier and its model count.
        (CLAUDE, OPENROUTER, {**_FAST, "extra_body": {"service_tier": "flex"}}, "flex"),
        (CLAUDE, OPENROUTER, {**_FAST, "extra_body": {"model": "openai/gpt-6-luna"}}, None),
        # A string enum, as a caller's code may hold the id, is sent as its value.
        (_OPENROUTER_MODEL, OPENROUTER, {**_FAST, "extra_body": {"model": _ModelId.OPUS}}, "fast"),
    ],
)
def test_openrouter_is_asked_for_the_fast_tier_of_a_claude_model(
    model: str, base_url: str, model_config: dict[str, Any], tier: str | None
) -> None:
    """On either transport the flag becomes OpenRouter's ``service_tier`` and is never sent."""
    # The reply reports its cost, as OpenRouter's do: a model that is no
    # catalog entry has no other price.
    reply = partial(_finish_reply, usage_extra={"cost": 0.01})
    with ScriptedOpenAIServer(reply) as server, _routed_to(server.base_url):
        result = KISSAgent("run-speed").run(
            model_name=model, prompt_template="hi", max_steps=3, max_budget=1.0, verbose=False,
            model_config={"base_url": base_url, "api_key": "sk-test", **model_config},
        )
    assert result == "done"
    assert [request.body.get("service_tier") for request in server.requests] == [tier]
    assert "run_speed" not in str(server.requests[0].body)
    if "use_responses_api" in model_config:
        responses = server.requests[0].path.endswith("/responses")
        assert responses == model_config["use_responses_api"]
