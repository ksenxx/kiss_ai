# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A model's family is its vendor whatever the route serves it (audit C2, F4).

``gpt-6-astra`` (OpenAI's own API) and ``openrouter/openai/gpt-6-astra`` are
one model, so the provider twin is neither a second opinion nor a fail-over
of "another family".  No code is patched: the credentials are set through
the configuration the routing reads.

Two configurations of one model are one worker exactly when its provider
is asked for the same reasoning: the last test sends real turns to local
endpoints and compares what they received with ``same_model_and_effort``.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from google.genai import types

from kiss.core import config as config_module
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.codex_model import CodexModel
from kiss.core.models.gemini_model import GeminiModel
from kiss.core.models.model_families import (
    fallback_of_another_family,
    family_of,
    other_family_model,
    other_worker_model,
    same_family,
    same_model_and_effort,
)
from kiss.core.models.model_info import (
    _NATIVE_PROVIDERS,
    OPENAI_COMPATIBLE_PROVIDERS,
    _configured_providers,
    _read_my_models,
    bedrock_model_id,
    delete_custom_model,
    model,
    registered_bedrock_model,
    save_custom_model,
)
from kiss.tests.core.models.anthropic_sse_harness import (
    ScriptedAnthropicServer,
    text_message_stream,
)
from kiss.tests.core.models.gemini_sse_harness import GeminiScript, chunk, serve, text_part
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer


def _configure_only(monkeypatch: pytest.MonkeyPatch, *api_key_names: str) -> None:
    """Blank every HTTP provider credential, then set the named ones."""
    for provider in OPENAI_COMPATIBLE_PROVIDERS:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, provider.api_key_name, "")
    for _prefix, _label, api_key_name in _NATIVE_PROVIDERS:
        if api_key_name is not None:
            monkeypatch.setattr(config_module.DEFAULT_CONFIG, api_key_name, "")
    for api_key_name in api_key_names:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, api_key_name, "configured-for-test")


@pytest.mark.parametrize(
    ("model_name", "family"),
    [
        ("openrouter/moonshotai/kimi-k3", "moonshot"),
        ("openrouter/~moonshotai/kimi-latest", "moonshot"),
        ("openrouter/z-ai/glm-4.7", "z-ai"),
    ],
)
def test_family_names(model_name: str, family: str) -> None:
    """The family is the vendor's name under OpenRouter's spellings, the ``~`` alias included."""
    assert family_of(model_name) == family


def test_a_provider_twin_is_no_second_opinion(monkeypatch: pytest.MonkeyPatch) -> None:
    """With OpenAI and OpenRouter configured, GPT's OpenRouter twin is not another family."""
    _configure_only(monkeypatch, "OPENAI_API_KEY", "OPENROUTER_API_KEY")
    chosen = other_family_model("gpt-6-astra")
    assert chosen is not None and chosen != "openrouter/openai/gpt-6-astra", chosen
    assert not same_family(chosen, "gpt-6-astra"), chosen


@pytest.mark.parametrize(
    ("model_name", "own_key", "twin"),
    [
        ("gpt-6-astra", "OPENAI_API_KEY", "openrouter/openai/gpt-6-astra"),
        ("gemini-3.1-pro-preview", "GEMINI_API_KEY", "openrouter/google/gemini-3.1-pro-preview"),
    ],
)
def test_fail_over_prefers_a_configured_other_family_to_the_twin(
    monkeypatch: pytest.MonkeyPatch, model_name: str, own_key: str, twin: str
) -> None:
    """The declared OpenRouter twin loses to a configured model of another family.

    The caller's own provider, OpenRouter (the twin's route) and Anthropic
    are configured: the fail-over must be the Anthropic model, not the
    twin that shares the refusal, filter or cap that triggered it.
    """
    _configure_only(monkeypatch, own_key, "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")
    assert fallback_of_another_family(model_name) == "claude-opus-5-5", twin


def _put_on_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *clis: str) -> None:
    """Make ``PATH`` hold only the named CLIs, as executables that are looked up and never run."""
    for cli in clis:
        executable = f"{cli}.cmd" if sys.platform == "win32" else cli
        (tmp_path / executable).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))


_BEDROCK = "AWS_BEARER_TOKEN_BEDROCK"


@pytest.mark.parametrize(
    ("model", "keys", "clis", "expected"),
    [
        ("gpt-6-astra", f"OPENAI_API_KEY {_BEDROCK}", "", ""),
        ("gpt-6-astra", f"OPENAI_API_KEY {_BEDROCK}", "claude", "cc/opus"),
        ("gemini-3.1-pro-preview", f"GEMINI_API_KEY {_BEDROCK}", "codex", "codex/default"),
        ("gpt-6-astra", f"OPENAI_API_KEY {_BEDROCK}", "claude codex", "cc/opus"),
    ],
)
def test_a_native_route_is_a_second_opinion_only_where_there_was_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str, keys: str, clis: str, expected: str
) -> None:
    """Bedrock answers only an installation without another family (audit C5, F1).

    Without a CLI, OpenAI plus Bedrock was told no other family is
    configured (``""``: the strongest Bedrock model registered); with one,
    the CLI model stays the answer.
    """
    _put_on_path(monkeypatch, tmp_path, *clis.split())
    _configure_only(monkeypatch, *keys.split())
    assert other_family_model(model) == (expected or registered_bedrock_model(cheapest=False))


def _openai_reply(request: Request) -> Reply:
    """Responder: a complete reply of the API the request is for, Responses or Chat Completions."""
    if request.path.endswith("/responses"):
        text = {"type": "output_text", "text": "ok", "annotations": []}
        message = {"type": "message", "id": "m", "role": "assistant", "status": "completed"}
        return Reply(
            json_body={
                "id": "r",
                "object": "response",
                "status": "completed",
                "model": "gpt-6-astra",
                "output": [message | {"content": [text]}],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            }
        )
    message = {"role": "assistant", "content": "ok"}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    return Reply(
        json_body={
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6-astra",
            "choices": [choice],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )


class _Endpoints:
    """Local endpoints of the three API styles, each recording the requests it receives."""

    def __init__(
        self, anthropic: ScriptedAnthropicServer, gemini: GeminiScript, openai: ScriptedOpenAIServer
    ) -> None:
        self.anthropic, self.gemini, self.openai = anthropic, gemini, openai

    def asked_for(self, name: str, config: dict[str, Any]) -> Any:
        """Run one turn of *name* under *config*; return the reasoning its endpoint was asked for.

        The adapter is the one the model factory builds for the pair.
        """
        turn = model(name, model_config=config)
        try:
            turn.initialize("hi")
            turn.generate()
        finally:
            turn.client.close()  # type: ignore[attr-defined]
        if isinstance(turn, AnthropicModel):
            return self.anthropic.requests[-1]["output_config"]["effort"]
        if isinstance(turn, GeminiModel):
            thinking = self.gemini.requests[-1]["generationConfig"]["thinkingConfig"]
            return thinking.get("thinking_level", thinking.get("thinking_budget"))
        body = self.openai.requests[-1].body
        # Chat Completions takes ``reasoning_effort``, the Responses API ``reasoning.effort``.
        return body.get("reasoning_effort", (body.get("reasoning") or {}).get("effort"))


@pytest.fixture
def endpoints(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Endpoints]:
    """The three local endpoints, configured as the endpoints of their providers."""
    _configure_only(monkeypatch, "ANTHROPIC_API_KEY", "GEMINI_API_KEY")
    with (
        ScriptedAnthropicServer(text_message_stream()) as anthropic,
        ScriptedOpenAIServer(_openai_reply) as openai,
        contextlib.contextmanager(serve)() as (gemini_url, gemini),
    ):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", anthropic.base_url)
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", gemini_url)
        gemini.play([chunk([text_part("ok")], finish_reason="STOP")])
        yield _Endpoints(anthropic, gemini, openai)


_LOW = types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)

REASONING: dict[str, list[tuple[dict[str, Any], Any]]] = {
    "claude-opus-5-5": [
        ({}, "high"),
        ({"output_config": {"effort": "high"}}, "high"),
        ({"output_config": {"effort": "low"}}, "low"),
        ({"reasoning_effort": "low"}, "low"),
        ({"reasoning_effort": "max", "output_config": {"effort": "low"}}, "max"),
        ({"reasoning": {"effort": "low"}}, "high"),
        ({"reasoning_effort": None, "output_config": {"effort": None}}, "high"),
        ({"reasoning_effort": None, "output_config": {"effort": "low"}}, "low"),
    ],
    "gemini-3-flash-preview": [
        ({}, "HIGH"),
        ({"reasoning_effort": "xhigh"}, "HIGH"),
        ({"reasoning_effort": "max"}, "HIGH"),
        ({"reasoning_effort": "low"}, "LOW"),
        ({"thinking_config": {"thinking_level": "low"}}, "LOW"),
        ({"thinking_config": {"thinkingLevel": "low"}}, "LOW"),
        ({"thinking_config": _LOW}, "LOW"),
        ({"reasoning_effort": "max", "thinking_config": _LOW}, "HIGH"),
        ({"thinking_config": {"thinking_budget": 512}}, 512),
        ({"thinking_config": {"thinking_budget": 0}}, 0),
        ({"reasoning_effort": None, "thinking_config": {"thinking_level": None}}, "HIGH"),
        ({"reasoning_effort": "", "thinking_config": _LOW}, "LOW"),
        ({"reasoning_effort": None, "thinking_config": {"thinking_level": "low"}}, "LOW"),
    ],
    "gpt-6-astra": [
        ({}, "high"),
        ({"reasoning": {"effort": "low"}}, "low"),
        ({"reasoning_effort": "low"}, "low"),
        ({"reasoning_effort": "high", "reasoning": {"effort": "low"}}, "high"),
        ({"reasoning_effort": None}, None),
        ({"reasoning": {"effort": None}}, None),
        ({"reasoning_effort": None, "reasoning": {"effort": "low"}}, "low"),
    ],
}
"""Per model, each configuration with the reasoning its provider is asked for under it.

The catalog runs all three models at ``high``.  A provider's own spelling
of the effort (``output_config.effort``, ``thinking_config``,
``reasoning.effort``) ranks between the portable ``reasoning_effort`` and
the catalog's level, and means nothing to another provider's adapter;
Gemini has no level above ``high``.  A null setting is none (to Gemini,
an empty portable one too), except to the OpenAI adapters: they take a
key that is there for the caller's choice and ask for no effort, which
is the provider's default, unless the other spelling names a level.
"""


@pytest.mark.parametrize(
    ("name", "responses_api"),
    [
        ("claude-opus-5-5", None),
        ("gemini-3-flash-preview", None),
        ("gpt-6-astra", True),
        ("gpt-6-astra", False),
    ],
    ids=["anthropic", "gemini", "openai-responses", "openai-chat-completions"],
)
def test_one_effort_is_one_reasoning_asked_of_the_provider(
    name: str, responses_api: bool | None, endpoints: _Endpoints
) -> None:
    """Two configurations are one worker exactly when the provider is asked for the same reasoning.

    The effort was read from ``reasoning_effort`` and the catalog alone:
    a provider's own setting was ignored (two sub-agents at native ``low``
    and ``high`` passed for one worker, native and portable ``low`` for
    two) and Gemini's ``xhigh`` and ``max``, both sent as ``high``, for
    three.  ``gpt-6-astra`` goes through each of the two OpenAI APIs.
    """
    route: dict[str, Any] = {}
    if responses_api is not None:
        url = endpoints.openai.base_url
        route = {"base_url": url, "api_key": "k", "use_responses_api": responses_api}
    turns = [(route | config, asked) for config, asked in REASONING[name]]
    for config, asked in turns:
        assert endpoints.asked_for(name, config) == asked, config
    for (config_a, asked_a), (config_b, asked_b) in itertools.combinations(turns, 2):
        same = same_model_and_effort(name, name, config_a, config_b)
        assert same == (asked_a == asked_b), (config_a, config_b)


def test_the_codex_cli_reads_no_effort_but_the_portable_one() -> None:
    """``CodexModel._effort_level`` knows ``reasoning_effort`` and the catalog only."""
    native = {"reasoning": {"effort": "low"}, "output_config": {"effort": "low"}}
    assert same_model_and_effort("codex/default", "codex/default", native)
    assert not same_model_and_effort("codex/default", "codex/default", {"reasoning_effort": "low"})


def _launch(name: str) -> list[str]:
    """The command line the factory's adapter for *name* starts its CLI with."""
    adapter = model(name)
    assert isinstance(adapter, ClaudeCodeModel | CodexModel)
    return adapter._build_cli_args("prompt-file")


@pytest.mark.parametrize("base", ["cc/opus", "cc/sonnet", "codex/gpt-6-astra"])
def test_an_unlisted_xhigh_alias_is_another_worker_only_when_its_cli_is_launched_apart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base: str
) -> None:
    """``cc/opus-xhigh`` is ``cc/opus``: Claude Code gets the same model and no effort for both.

    The catalog lists none of these aliases.  The Codex CLI's adapter reads
    the level off the suffix (``model_reasoning_effort="xhigh"``); Claude
    Code's sends ``--effort`` for a level of the catalog only, yet the
    alias used to pass for another worker than the model it is launched as.
    """
    _put_on_path(monkeypatch, tmp_path, "claude", "codex")
    alias = f"{base}-xhigh"
    apart = _launch(base) != _launch(alias)
    assert apart == base.startswith("codex/")
    assert same_model_and_effort(base, alias) == (not apart)


def test_an_effort_suffix_bedrock_is_not_sent_names_no_other_worker() -> None:
    """A level the catalog does not list for a Bedrock id is not another worker (audit C5-7).

    Bedrock is sent the id without the suffix, and with no entry to read a
    level from, the adapter asks for none: the name runs exactly as the id
    does, yet it passed for a second worker.  A level the catalog lists is
    asked for, and stays one.
    """
    base = "bedrock/us.openai.gpt-5.4"
    assert bedrock_model_id(f"{base}-high") == bedrock_model_id(base) == "us.openai.gpt-5.4"
    assert same_model_and_effort(base, f"{base}-high")
    astra = "bedrock/us.openai.gpt-6-astra"
    assert bedrock_model_id(f"{astra}-xhigh") == bedrock_model_id(astra)
    assert not same_model_and_effort(astra, f"{astra}-xhigh")
    # A gateway named in the configuration is not Bedrock: it is sent each name as written,
    # less an alias the catalog lists for that very name, at that entry's level.  The EU id,
    # which the catalog does not list, used to take both from ``gpt-6-astra`` (C5-RR1).
    gateway = {"base_url": _GATEWAY, "api_key": "k"}
    eu = "bedrock/eu.openai.gpt-6-astra"
    pairs = ((base, "-high"), (eu, "-high"), (eu, "-xhigh"), (astra, "-high"), (astra, "-xhigh"))
    sent: list[tuple[str, str]] = []
    for name, suffix in pairs:
        sent = [
            (built._api_model_name, built.default_reasoning_effort)  # type: ignore[attr-defined]
            for built in (model(name, gateway), model(name + suffix, gateway))
        ]
        one = same_model_and_effort(name, name + suffix, gateway, gateway)
        assert one == (sent[0] == sent[1]), (name, suffix, sent)
    assert sent == [(astra, "high"), (astra, "xhigh")]


_GATEWAY = "http://127.0.0.1:9/v1"


def test_registered_gateway_names_are_told_apart_letter_for_letter() -> None:
    """Models with an endpoint of their own are equal only to themselves (audit C5-8).

    A gateway serves each name it is registered under as it is spelled.
    The names were compared as the routes of a bundled model are, dots as
    dashes and in lower case, so three models passed for one worker.
    """
    names = ("lab.a", "lab-a", "Lab-A")
    try:
        for name in names:
            assert save_custom_model(name, endpoint=_GATEWAY) is None
        for one, other in itertools.product(names, repeat=2):
            assert same_model_and_effort(one, other) == (one == other), (one, other)
    finally:
        for name in names:
            delete_custom_model(name)
    assert same_model_and_effort("lab.a", "lab-a")  # names of no gateway: one unknown model


class _Watch:
    """A profile function that counts the calls of *function* while it is installed.

    Nothing is replaced: the code under test runs as it is.  An *edit* is
    run once, as the first of those calls returns: a real Settings edit,
    made at a point where the edit of another thread can land.
    """

    def __init__(self, function: Any, edit: Callable[[], str | None] | None = None) -> None:
        self.code = function.__code__
        self.edit = edit
        self.edit_errors: list[str | None] = []
        self.calls = 0

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if frame.f_code is not self.code:
            return
        if event == "call":
            self.calls += 1
        elif event == "return" and self.edit is not None:
            edit, self.edit = self.edit, None
            self.edit_errors.append(edit())

    def __enter__(self) -> _Watch:
        sys.setprofile(self)
        return self

    def __exit__(self, *exc_info: object) -> None:
        sys.setprofile(None)


@pytest.mark.parametrize("registered_first", [True, False])
def test_a_settings_edit_during_a_comparison_leaves_a_model_equal_to_itself(
    registered_first: bool,
) -> None:
    """One reading of the registry answers for both models of a comparison (audit C5-2).

    ``openai/gpt-6-astra`` is the bundled GPT until a gateway is registered
    under that name, and that gateway's model from then on.  The edit lands
    right after the registry is first read.  The comparison used to read
    it again for every question, so the name was the gateway's model by
    one answer and the bundled one by the next: a worker that differed
    from itself, which the fan-out guard then let run twice.
    """
    name = "openai/gpt-6-astra"
    add = functools.partial(save_custom_model, name, endpoint=_GATEWAY)
    remove = functools.partial(delete_custom_model, name)
    try:
        if registered_first:
            assert add() is None
        with _Watch(_read_my_models, remove if registered_first else add) as registry:
            same = same_model_and_effort(name, name)
        assert registry.edit_errors == [None]  # the edit was made, during the comparison
        assert same
    finally:
        remove()


_BEDROCK_GPT = "bedrock/global.openai.gpt-6-astra"  # the strongest GPT, on its cheapest profile


def test_bedrock_alone_is_a_second_opinion_of_either_family(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bedrock serves Claude and GPT: with it alone, each has the other (audit C5-9).

    The Bedrock slot stood for the default model alone, a Claude one, so a
    Claude caller was told that no other family is configured and its
    fail-over had nothing to switch to.

    A registry with ``bedrock/`` models of one family still leaves that
    family's caller without another: not reachable here, as a checkout
    reads the bundled catalog, which lists both.
    """
    _put_on_path(monkeypatch, tmp_path)
    _configure_only(monkeypatch, _BEDROCK)
    claude = registered_bedrock_model(cheapest=False)
    assert claude is not None and family_of(claude) == "anthropic"
    for caller in (claude, "claude-opus-5-5", "cc/opus"):
        assert other_family_model(caller) == _BEDROCK_GPT
        assert fallback_of_another_family(caller) == _BEDROCK_GPT
    assert other_family_model(_BEDROCK_GPT) == claude


def test_one_choice_of_a_worker_reads_the_credentials_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``other_worker_model`` decides on one reading of the credentials (audit C5-10).

    Every candidate was checked against a reading of its own (both CLIs
    searched for, the AWS credentials resolved), the ones no caller would
    get included: 21 readings where Bedrock is the only provider.  The
    next choice reads them anew, so a credential added since counts.
    """
    _put_on_path(monkeypatch, tmp_path)
    _configure_only(monkeypatch, _BEDROCK)
    caller = registered_bedrock_model(cheapest=False)
    assert caller is not None
    with _Watch(_configured_providers) as credentials:
        pin = other_worker_model(caller)
    assert (credentials.calls, pin) == (1, _BEDROCK_GPT)
    _configure_only(monkeypatch, _BEDROCK, "OPENAI_API_KEY")
    with _Watch(_configured_providers) as credentials:
        pin = other_worker_model(caller)
    assert (credentials.calls, pin) == (1, "gpt-6-astra")
