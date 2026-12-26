# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end tests: what a ``cc/`` or ``codex/`` turn costs.

With the subscription switch on, the CLI bills the user's plan and a turn
costs KISS nothing.  With the switch off the CLI inherits the API key and
every token is API spend: the turn must be priced at the underlying API
model's catalog rate, exactly as a direct ``claude-*`` / ``gpt-*`` call
would be, so the budget guard and the cost in the UI stay honest.

Each test runs the real adapter (and, where stated, a real
:class:`KISSAgent`) against a stand-in ``claude`` / ``codex`` executable
on PATH that prints a scripted ``stream-json`` / JSONL turn.

Run with::

    uv run pytest src/kiss/tests/core/test_cli_model_api_billing.py -v
"""

import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.core import processes, stop_signal
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models import codex_model
from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.codex_model import CodexModel
from kiss.core.models.model_info import calculate_cost
from kiss.tests.conftest import install_cli_script, posix_only
from kiss.tests.server.pause import Pause

pytestmark = posix_only("the fake CLIs are POSIX scripts")

TASK = "Say the word."

# A stand-in CLI: reads the prompt on stdin, prints the events listed in
# its JSON file (one per line) and exits 0, or with the code of an
# ``{"type": "exit", "code": N}`` entry (a CLI that dies mid-turn).  As
# ``codex app-server`` it appends the ``CODEX_API_KEY`` it was given to
# ``<events>.asked`` and lists the model named in ``<events-stem>.default``
# (none when that file is missing) as the default.
_FAKE_CLI = """#!/usr/bin/env python3
import json, os, pathlib, sys
events = pathlib.Path({events_path!r})
if sys.argv[1:2] == ["app-server"]:
    with open(f"{{events}}.asked", "a") as asked:
        asked.write(os.environ.get("CODEX_API_KEY", "") + "\\n")
    default = events.with_suffix(".default")
    data = [{{"id": default.read_text(), "isDefault": True}}] if default.exists() else []
    for line in sys.stdin:
        rpc_id = json.loads(line).get("id")
        if rpc_id is not None:
            result = {{}} if rpc_id == 1 else {{"data": data}}
            print(json.dumps({{"id": rpc_id, "result": result}}), flush=True)
    sys.exit(0)
sys.stdin.read()
for event in json.loads(events.read_text()):
    if event.get("type") == "exit":
        sys.exit(event["code"])
    print(json.dumps(event), flush=True)
"""

_CLAUDE_USAGE = {
    "input_tokens": 1000,
    "output_tokens": 500,
    "cache_read_input_tokens": 2000,
    "cache_creation_input_tokens": 400,
    "cache_creation": {"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 100},
}
_CLAUDE_COUNTS = (1000, 500, 2000, 300, 100)

_CODEX_USAGE = {"input_tokens": 1000, "cached_input_tokens": 600, "output_tokens": 200}
_CODEX_COUNTS = (400, 200, 600, 0)


def _install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> Path:
    """Put a fake *name* CLI on PATH; return the file its events are read from."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    events_path = tmp_path / f"{name}-events.json"
    install_cli_script(bin_dir / name, _FAKE_CLI.format(events_path=str(events_path)))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return events_path


def _claude_turn(
    text: str = "word",
    init_model: str | None = "claude-opus-5-5",
    model_usage: dict[str, Any] | None = None,
    total_cost_usd: float | None = None,
    key_source: str | None = None,
) -> list[dict[str, Any]]:
    """A complete ``stream-json`` turn: optional init event, text, result."""
    events: list[dict[str, Any]] = []
    if init_model:
        init = {"type": "system", "subtype": "init", "model": init_model}
        events.append(init if key_source is None else {**init, "apiKeySource": key_source})
    events.append({"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}})
    result: dict[str, Any] = {"type": "result", "result": text, "usage": _CLAUDE_USAGE}
    if model_usage is not None:
        result["modelUsage"] = model_usage
    if total_cost_usd is not None:
        result["total_cost_usd"] = total_cost_usd
    events.append(result)
    return events


def _codex_turn(text: str = "word") -> list[dict[str, Any]]:
    """A complete ``codex exec --json`` turn."""
    return [
        {"type": "thread.started", "thread_id": "t-1"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
        {"type": "turn.completed", "usage": _CODEX_USAGE},
    ]


def _haiku_request(input_tokens: int, with_start: bool) -> list[dict[str, Any]]:
    """One Claude Haiku 5.5 API request of *input_tokens* prompt and 200
    output tokens, optionally without its ``message_start`` event."""
    start = {
        "type": "message_start",
        "message": {"model": "claude-haiku-5-5", "usage": {"input_tokens": input_tokens}},
    }
    delta = {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"input_tokens": input_tokens, "output_tokens": 200},
    }
    return [start, delta] if with_start else [delta]


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake ``claude`` on PATH with an API key in the environment."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-test")
    monkeypatch.setattr(DEFAULT_CONFIG, "CLAUDE_CODE_OAUTH_TOKEN", "")
    return _install(tmp_path, monkeypatch, "claude")


@pytest.fixture
def fake_codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake ``codex`` on PATH with an API key in the environment.

    An inherited ``CODEX_API_KEY`` would win over the test's
    ``OPENAI_API_KEY`` (and be recorded by the stand-in): it is removed.
    """
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setattr(DEFAULT_CONFIG, "CODEX_ACCESS_TOKEN", "")
    return _install(tmp_path, monkeypatch, "codex")


def _run_agent(model_name: str, tmp_path: Path) -> KISSAgent:
    """Run one non-agentic turn of a real agent on *model_name*."""
    agent = KISSAgent("cli billing e2e")
    agent.run(
        model_name=model_name,
        prompt_template=TASK,
        is_agentic=False,
        verbose=False,
        model_config={"work_dir": str(tmp_path), "timeout": 30},
    )
    return agent


# --- Claude Code --------------------------------------------------------


def test_cc_subscription_turn_is_free(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch on: the plan pays, the agent's budget sees $0 (tokens counted)."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", True)
    fake_claude.write_text(json.dumps(_claude_turn()))
    agent = _run_agent("cc/opus", tmp_path)
    assert agent.budget_used == 0.0
    assert agent.total_tokens_used == sum(_CLAUDE_COUNTS)
    assert agent.last_call_usage is not None
    assert agent.last_call_usage["cost"] == 0.0


def test_cc_api_key_turn_is_billed_at_the_resolved_model(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch off: ``cc/opus`` is priced as the ``claude-opus-5-5`` the CLI
    resolved it to, cache tiers (5m and 1h writes, reads) included."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.write_text(json.dumps(_claude_turn()))
    agent = _run_agent("cc/opus", tmp_path)
    expected = calculate_cost("claude-opus-5-5", *_CLAUDE_COUNTS)
    assert expected > 0
    assert agent.budget_used == pytest.approx(expected)
    assert agent.last_call_usage is not None
    assert agent.last_call_usage["cost"] == pytest.approx(expected)
    assert agent.last_call_usage["cache_write"] == 400


def test_cc_api_key_turn_uses_the_name_after_the_prefix_when_the_stream_is_silent(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No event names the model: ``cc/claude-sonnet-5-5`` bills as ``claude-sonnet-5-5``."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.write_text(json.dumps(_claude_turn(init_model=None)))
    agent = _run_agent("cc/claude-sonnet-5-5", tmp_path)
    assert agent.budget_used == pytest.approx(calculate_cost("claude-sonnet-5-5", *_CLAUDE_COUNTS))


def test_cc_api_key_turn_prices_a_dated_snapshot_from_model_usage(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The result's ``modelUsage`` id outranks the init event, and a dated
    snapshot id bills as its undated catalog entry."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.write_text(
        json.dumps(
            _claude_turn(
                init_model="claude-opus-5-5",
                model_usage={"claude-haiku-5-5-20261001": {"inputTokens": 1000}},
            )
        )
    )
    agent = _run_agent("cc/sonnet", tmp_path)
    assert agent.budget_used == pytest.approx(calculate_cost("claude-haiku-5-5", *_CLAUDE_COUNTS))


def test_cc_api_key_turn_on_an_uncatalogued_model_uses_the_cli_estimate(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model id the catalog does not know bills at the CLI's ``total_cost_usd``."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    turn = _claude_turn(init_model="claude-zeta-9", total_cost_usd=0.42)
    fake_claude.write_text(json.dumps(turn))
    agent = _run_agent("cc/opus", tmp_path)
    assert agent.budget_used == pytest.approx(0.42)


def test_cc_api_key_turn_on_an_uncatalogued_model_without_an_estimate_raises(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No catalog price and no CLI estimate: the budget cannot be kept, so the run stops."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.write_text(json.dumps(_claude_turn(init_model="claude-zeta-9")))
    with pytest.raises(KISSError, match="unknown model 'claude-zeta-9'"):
        _run_agent("cc/opus", tmp_path)


def test_cc_api_key_turn_cut_at_tool_calls_is_billed_from_the_partial_usage(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool-bearing turn stops at the ``tool_calls`` block, before the
    ``result`` event (the CLI is killed there, so the later
    ``message_delta`` is never read); the usage and the model id seen in
    ``message_start`` still price the turn."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    tool_calls = json.dumps({"tool_calls": [{"name": "echo", "arguments": {"x": "hi"}}]})
    fake_claude.write_text(
        json.dumps(
            [
                {
                    "type": "message_start",
                    "message": {
                        "model": "claude-opus-5-5",
                        "usage": {"input_tokens": 1000, "output_tokens": 1},
                    },
                },
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": tool_calls + "\nand then more text"},
                },
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"input_tokens": 1000, "output_tokens": 500},
                },
            ]
        )
    )
    model = ClaudeCodeModel("cc/opus", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": TASK}]
    calls, _content, response = model.generate_and_process_with_tools(
        {"echo": lambda x: x}  # noqa: E731 - the tool is never run here
    )
    assert [c["name"] for c in calls] == ["echo"]
    assert response["model"] == "claude-opus-5-5"
    assert response["usage"]["input_tokens"] == 1000
    assert model.extract_cost_from_response(response) == pytest.approx(
        calculate_cost("claude-opus-5-5", 1000, response["usage"]["output_tokens"])
    )


@pytest.mark.parametrize(("call_text", "haiku_read"), [("```json\n{}\n```", False), ("{}", True)])
def test_cc_request_is_priced_under_the_model_that_served_it(
    fake_claude: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    call_text: str,
    haiku_read: bool,
) -> None:
    """A request's usage is priced under its own model, not the turn's last one.

    After a fenced tool call the stream is read on for the message's
    final usage and ends at the next ``message_start``; that request is
    not read, yet its model replaced the model of the usage kept: an
    Opus request billed at Haiku's rate, $0.0004 for $0.0167 (real CLI
    2.1.332 against a stand-in API, 2026-11-26).  After a bare call the
    next request is read too, and both were priced under the second's
    model.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    tool_calls = json.dumps({"tool_calls": [{"name": "echo", "arguments": {"result": "hi"}}]})
    text = call_text.format(tool_calls)
    opus_request = [
        {"type": "message_start", "message": {"model": "claude-opus-5-5", "usage": {}}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "max_tokens"},
            "usage": {"input_tokens": 1000, "output_tokens": 500},
        },
    ]
    fake_claude.write_text(json.dumps(opus_request + _haiku_request(9, with_start=True)))
    model = ClaudeCodeModel("cc/opus", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": TASK}]
    _calls, _content, response = model.generate_and_process_with_tools({"echo": _finish})
    expected = calculate_cost("claude-opus-5-5", 1000, 500)
    if haiku_read:
        expected += calculate_cost("claude-haiku-5-5", 9, 200)
    assert response["requests"] == 1 + haiku_read
    assert model.extract_cost_from_response(response) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("served", "priced_as"),
    [
        ("claude-haiku-5-5", "claude-haiku-5-5"),
        ("claude-haiku-5-5-20261001", "claude-haiku-5-5"),
        ("claude-unlisted-9", "claude-opus-5-5"),
    ],
)
def test_cc_single_request_is_priced_under_the_model_that_served_it(
    served: str,
    priced_as: str,
    fake_claude: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model a ``message_start`` names outranks the key of the result's ``modelUsage``.

    The CLI keys ``modelUsage`` by the model it asked for, the API names
    the one that answered, as a dated snapshot or not.  The one request
    of a turn was priced under the first, where each of several is priced
    under the second.  A name the catalog does not know leaves the
    request with the turn's model.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    result = {
        "type": "result",
        "result": "word",
        "usage": {"input_tokens": 9, "output_tokens": 200},
        "modelUsage": {"claude-opus-5-5": {"inputTokens": 9}},
    }
    start, delta = _haiku_request(9, with_start=True)
    start["message"]["model"] = served
    fake_claude.write_text(json.dumps([start, delta, result]))
    agent = _run_agent("cc/opus", tmp_path)
    assert agent.budget_used == pytest.approx(calculate_cost(priced_as, 9, 200))


def test_cc_usage_recovered_from_a_failed_turn_is_priced_like_a_whole_turn(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI dies after one complete message: the generation raises, the
    usage it had reported is recovered once, and it is API spend under the
    model the stream named."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.write_text(
        json.dumps(
            [
                {
                    "type": "message_start",
                    "message": {"model": "claude-opus-5-5", "usage": {"input_tokens": 10}},
                },
                {"type": "message_delta", "usage": {"input_tokens": 10, "output_tokens": 20}},
                {"type": "exit", "code": 1},
            ]
        )
    )
    model = ClaudeCodeModel("cc/opus", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": TASK}]
    with pytest.raises(KISSError):
        model.generate()
    partial = model.take_partial_usage_response()
    assert partial == {
        "usage": {"input_tokens": 10, "output_tokens": 20},
        "model": "claude-opus-5-5",
        "api_billed": True,
        "requests": 1,
        "request_usages": [
            {"input_tokens": 10, "output_tokens": 20, "model": "claude-opus-5-5"}
        ],
    }
    assert model.extract_cost_from_response(partial) == pytest.approx(
        calculate_cost("claude-opus-5-5", 10, 20)
    )
    assert model.take_partial_usage_response() is None, "recovered once"
    assert model.extract_cost_from_response("not a dict") is None


def _modifier_turn(
    first: dict[str, str], second: dict[str, str], result_usage: dict[str, Any]
) -> list[dict[str, Any]]:
    """Two API messages whose ``message_start`` usage carries *first* / *second*
    modifiers, then the CLI's terminal ``result`` summing only the counters."""
    return [
        {"type": "system", "subtype": "init", "model": "claude-opus-5-5"},
        {
            "type": "message_start",
            "message": {
                "model": "claude-opus-5-5",
                "usage": {"input_tokens": 600, "output_tokens": 1, **first},
            },
        },
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 300},
        },
        {"type": "message_stop"},
        {
            "type": "message_start",
            "message": {
                "model": "claude-opus-5-5",
                "usage": {"input_tokens": 400, "output_tokens": 1, **second},
            },
        },
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 200},
        },
        {"type": "message_stop"},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "word"}]}},
        {"type": "result", "result": "word", "usage": result_usage},
    ]


@pytest.mark.parametrize(
    ("first", "second", "factors"),
    [
        ({"inference_geo": "us"}, {"inference_geo": "us"}, (1.1, 1.1)),
        ({"speed": "fast"}, {"speed": "fast"}, (2.0, 2.0)),
        (
            {"speed": "fast", "inference_geo": "us"},
            {"speed": "fast", "inference_geo": "us"},
            (2.2, 2.2),
        ),
        ({"speed": "standard", "inference_geo": "global"}, {}, (1.0, 1.0)),
        # Messages disagree (fast mode fell back to standard speed AND
        # standard pricing at its rate limit): each message is priced at
        # the speed it was served at.
        ({"speed": "standard"}, {"speed": "fast"}, (1.0, 2.0)),
        ({"inference_geo": "us"}, {"inference_geo": "global"}, (1.1, 1.0)),
    ],
)
def test_cc_api_key_turn_is_scaled_by_the_speed_and_geo_the_messages_report(
    fake_claude: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: dict[str, str],
    second: dict[str, str],
    factors: tuple[float, float],
) -> None:
    """Fast mode (2x) and US-only inference (1.1x) are reported per API
    message in ``usage``; the CLI's ``result`` sums only the counters, so
    the modifiers seen in the stream must still price the turn, each
    message at the modifiers its own usage reports
    (https://platform.claude.com/docs/en/build-with-claude/fast-mode,
    https://code.claude.com/docs/en/fast-mode#handle-rate-limits,
    https://platform.claude.com/docs/en/manage-claude/data-residency).
    The counters the ``result`` holds beyond the messages (the cache
    tokens of this fixture) bill at the turn's merged modifiers, where
    the priced value wins."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.write_text(json.dumps(_modifier_turn(first, second, _CLAUDE_USAGE)))
    agent = _run_agent("cc/opus", tmp_path)
    cost = calculate_cost
    expected = (
        cost("claude-opus-5-5", 600, 300) * factors[0]
        + cost("claude-opus-5-5", 400, 200) * factors[1]
        + cost("claude-opus-5-5", 0, 0, 2000, 300, 100, single_request=False) * max(factors)
    )
    assert agent.budget_used == pytest.approx(expected)


def test_cc_result_usage_modifiers_fill_in_what_the_stream_did_not_report(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``result`` whose usage names the modifiers names the LAST message's
    (the CLI's usage reducer sums the counters and copies ``speed`` /
    ``inference_geo`` from the newest message): they price a message that
    reported none of its own, never outrank one that did, and price the
    counters the result holds beyond the messages."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    usage = {**_CLAUDE_USAGE, "speed": "standard", "inference_geo": "global"}
    fake_claude.write_text(json.dumps(_modifier_turn({"speed": "fast"}, {}, usage)))
    agent = _run_agent("cc/opus", tmp_path)
    cost = calculate_cost
    expected = (
        cost("claude-opus-5-5", 600, 300) * 2.0
        + cost("claude-opus-5-5", 400, 200)
        + cost("claude-opus-5-5", 0, 0, 2000, 300, 100, single_request=False)
    )
    assert agent.budget_used == pytest.approx(expected)


def test_cc_usage_recovered_from_a_failed_turn_keeps_its_modifiers(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The modifiers of a message cut short survive into the recovered usage."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.write_text(
        json.dumps(
            [
                {
                    "type": "message_start",
                    "message": {
                        "model": "claude-opus-5-5",
                        "usage": {"input_tokens": 10, "speed": "fast", "inference_geo": "us"},
                    },
                },
                {"type": "message_delta", "usage": {"input_tokens": 10, "output_tokens": 20}},
                {"type": "exit", "code": 1},
            ]
        )
    )
    model = ClaudeCodeModel("cc/opus", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": TASK}]
    with pytest.raises(KISSError):
        model.generate()
    partial = model.take_partial_usage_response()
    assert partial["usage"] == {
        "input_tokens": 10,
        "output_tokens": 20,
        "speed": "fast",
        "inference_geo": "us",
    }
    assert model.extract_cost_from_response(partial) == pytest.approx(
        calculate_cost("claude-opus-5-5", 10, 20) * 2.2
    )


def test_cc_us_geo_on_a_pre_4_6_model_bills_standard(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Haiku 4.5 predates ``inference_geo``; the field cannot raise its price."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    turn = _modifier_turn({"inference_geo": "us"}, {"inference_geo": "us"}, _CLAUDE_USAGE)
    for event in turn:
        if event["type"] == "system":
            event["model"] = "claude-haiku-4-5"
        if event["type"] == "message_start":
            event["message"]["model"] = "claude-haiku-4-5"
    fake_claude.write_text(json.dumps(turn))
    agent = _run_agent("cc/haiku", tmp_path)
    assert agent.budget_used == pytest.approx(
        calculate_cost("claude-haiku-4-5", *_CLAUDE_COUNTS, single_request=False)
    )


def test_cc_turn_billing_is_fixed_when_the_cli_is_launched(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flipping the switch from the settings panel while a turn runs does
    not reprice that turn: it was launched with the API key, so it is API
    spend; the next turn, launched under the subscription, is free."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.write_text(json.dumps(_claude_turn()))
    model = ClaudeCodeModel("cc/opus", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": TASK}]
    model.token_callback = lambda _token: setattr(
        DEFAULT_CONFIG, "claude_code_use_subscription", True
    )
    _text, response = model.generate()
    assert DEFAULT_CONFIG.claude_code_use_subscription is True
    assert model.extract_cost_from_response(response) == pytest.approx(
        calculate_cost("claude-opus-5-5", *_CLAUDE_COUNTS)
    )
    model.token_callback = None
    _text, response = model.generate()
    assert model.extract_cost_from_response(response) is None


@pytest.mark.parametrize(
    ("use_subscription", "env_var", "key_source", "billed"),
    [
        (True, "ANTHROPIC_API_KEY", "apiKeyHelper", True),
        (False, "ANTHROPIC_API_KEY", "none", False),
        (False, "ANTHROPIC_AUTH_TOKEN", "none", True),
    ],
)
def test_cc_billing_follows_the_credential_the_cli_reports(
    fake_claude: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_subscription: bool,
    env_var: str,
    key_source: str,
    billed: bool,
) -> None:
    """The CLI's ``apiKeySource`` says which credential paid, after its settings.

    Claude's ``settings.json`` can supply a key (``apiKeyHelper``, ``env``)
    the launch environment never held, and blank one it did.  Read from
    the environment alone, a helper's key was API spend recorded as $0
    with the subscription switch on, and a turn that fell back to the
    login was billed $0.0167 it did not cost (real CLI 2.1.332 against a
    stand-in API, 2026-11-26).  ``none`` is a bearer credential: the
    subscription, unless the environment held ``ANTHROPIC_AUTH_TOKEN``.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", use_subscription)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv(env_var, "credential")
    fake_claude.write_text(json.dumps(_claude_turn(key_source=key_source)))
    expected = calculate_cost("claude-opus-5-5", *_CLAUDE_COUNTS) if billed else 0.0
    assert _run_agent("cc/opus", tmp_path).budget_used == pytest.approx(expected)


def test_cc_switch_off_without_an_api_key_still_bills_the_subscription(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No API key variable in the inherited environment: the CLI falls back
    to its login, so nothing is API spend."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    fake_claude.write_text(json.dumps(_claude_turn()))
    assert _run_agent("cc/opus", tmp_path).budget_used == 0.0


def test_cc_multi_request_turn_is_not_tiered_as_one_long_prompt(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Haiku 5.5 bills 5x above 100K prompt tokens per request.  A turn of
    two 60K-token requests sums to 120K but neither crossed the line, so
    the turn bills at the short-context rate; one 120K request does not."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    usage = {"input_tokens": 120_000, "output_tokens": 400}
    message = {"model": "claude-haiku-5-5", "usage": {"input_tokens": 60_000}}
    result = {"type": "result", "result": "word", "usage": usage}
    text = {"type": "assistant", "message": {"content": [{"type": "text", "text": "word"}]}}
    two_requests = [
        {"type": "message_start", "message": message},
        {"type": "message_delta", "usage": {"input_tokens": 60_000, "output_tokens": 200}},
        {"type": "message_start", "message": message},
        {"type": "message_delta", "usage": {"input_tokens": 60_000, "output_tokens": 200}},
        text,
        result,
    ]
    fake_claude.write_text(json.dumps(two_requests))
    short_rate = calculate_cost("claude-haiku-5-5", 120_000, 400, single_request=False)
    long_rate = calculate_cost("claude-haiku-5-5", 120_000, 400)
    assert long_rate == pytest.approx(5 * short_rate)
    assert _run_agent("cc/haiku", tmp_path).budget_used == pytest.approx(short_rate)

    fake_claude.write_text(json.dumps(two_requests[:2] + [text, result]))
    assert _run_agent("cc/haiku", tmp_path).budget_used == pytest.approx(long_rate)


def test_cc_multi_request_turn_bills_the_long_context_tier_of_each_long_request(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each request crossing Haiku 5.5's 100K line bills 5x on its own; the
    others stay at the short rate, whatever the turn's summed counters say."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    text = {"type": "assistant", "message": {"content": [{"type": "text", "text": "word"}]}}
    result = {
        "type": "result",
        "result": "word",
        "usage": {"input_tokens": 180_000, "output_tokens": 400},
        "total_cost_usd": 0.0,
    }
    events = _haiku_request(120_000, True) + _haiku_request(60_000, True) + [text, result]
    fake_claude.write_text(json.dumps(events))
    expected = calculate_cost("claude-haiku-5-5", 120_000, 200) + calculate_cost(
        "claude-haiku-5-5", 60_000, 200
    )
    assert expected > calculate_cost("claude-haiku-5-5", 180_000, 400, single_request=False)
    agent = _run_agent("cc/haiku", tmp_path)
    assert agent.budget_used == pytest.approx(expected)
    assert agent.total_tokens_used == 180_400


def test_cc_finished_messages_without_message_start_count_as_requests(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two short requests whose stream lacks ``message_start`` are two
    requests, not one 120K prompt billed at Haiku 5.5's long-context rate."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    text = {"type": "assistant", "message": {"content": [{"type": "text", "text": "word"}]}}
    result = {
        "type": "result",
        "result": "word",
        "usage": {"input_tokens": 120_000, "output_tokens": 400},
        "total_cost_usd": 0.0,
    }
    events = _haiku_request(60_000, False) + _haiku_request(60_000, False) + [text, result]
    fake_claude.write_text(json.dumps(events))
    agent = _run_agent("cc/claude-haiku-5-5", tmp_path)
    assert agent.budget_used == pytest.approx(2 * calculate_cost("claude-haiku-5-5", 60_000, 200))


# --- Codex -------------------------------------------------------------


def test_codex_subscription_turn_is_free(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch on: the ChatGPT plan pays, the agent's budget sees $0."""
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", True)
    fake_codex.write_text(json.dumps(_codex_turn()))
    agent = _run_agent("codex/gpt-5.5", tmp_path)
    assert agent.budget_used == 0.0
    assert agent.total_tokens_used == sum(_CODEX_COUNTS)


def test_codex_api_key_turn_is_billed_at_the_named_model(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch off: ``codex/gpt-5.5`` costs what a direct ``gpt-5.5`` call costs."""
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", False)
    fake_codex.write_text(json.dumps(_codex_turn()))
    agent = _run_agent("codex/gpt-5.5", tmp_path)
    expected = calculate_cost("gpt-5.5", *_CODEX_COUNTS)
    assert expected > 0
    assert agent.budget_used == pytest.approx(expected)
    assert agent.last_call_usage is not None
    assert agent.last_call_usage["cache_read"] == 600


def test_codex_turn_billing_is_fixed_when_the_cli_is_launched(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flipping the switch while a turn runs does not reprice that turn."""
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", False)
    fake_codex.write_text(json.dumps(_codex_turn()))
    model = CodexModel("codex/gpt-5.5", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": TASK}]
    model.token_callback = lambda _token: setattr(DEFAULT_CONFIG, "codex_use_subscription", True)
    _text, response = model.generate()
    assert DEFAULT_CONFIG.codex_use_subscription is True
    assert model.extract_cost_from_response(response) == pytest.approx(
        calculate_cost("gpt-5.5", *_CODEX_COUNTS)
    )
    model.token_callback = None
    _text, response = model.generate()
    assert model.extract_cost_from_response(response) is None


def test_codex_switch_off_without_an_api_key_still_bills_the_subscription(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No key anywhere (environment or settings): the CLI uses its login."""
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", False)
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setattr(DEFAULT_CONFIG, "OPENAI_API_KEY", "")
    fake_codex.write_text(json.dumps(_codex_turn()))
    assert _run_agent("codex/gpt-5.5", tmp_path).budget_used == 0.0


def test_codex_multi_request_turn_is_not_tiered_as_one_long_prompt(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``turn.completed`` sums the usage of every request in the turn.  Two
    200K-token requests (one per tool call) sum past gpt-5.5's 272K
    long-context line without any request crossing it: short-context
    rates.  The same sum from a turn without tool items is one request
    and bills the long-context tier."""
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", False)
    usage = {"input_tokens": 400_000, "cached_input_tokens": 0, "output_tokens": 2000}
    tool_item = {
        "type": "item.completed",
        "item": {"type": "mcp_tool_call", "server": "kiss", "tool": "echo", "status": "completed"},
    }
    text_item = {"type": "item.completed", "item": {"type": "agent_message", "text": "word"}}
    done = {"type": "turn.completed", "usage": usage}
    fake_codex.write_text(json.dumps([tool_item, text_item, done]))
    short_rate = calculate_cost("gpt-5.5", 400_000, 2000, single_request=False)
    long_rate = calculate_cost("gpt-5.5", 400_000, 2000)
    assert short_rate == pytest.approx(2 * calculate_cost("gpt-5.5", 200_000, 1000))
    assert long_rate > short_rate
    assert _run_agent("codex/gpt-5.5", tmp_path).budget_used == pytest.approx(short_rate)

    reasoning_item = {"type": "item.completed", "item": {"type": "reasoning", "text": "hmm"}}
    fake_codex.write_text(json.dumps([reasoning_item, text_item, done]))
    assert _run_agent("codex/gpt-5.5", tmp_path).budget_used == pytest.approx(long_rate)


def test_codex_usage_of_a_turn_that_fails_after_completing_is_billed_once(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI reports ``turn.completed`` and then exits non-zero: the
    generation raises, but the usage it reported is real spend, recovered
    exactly once.  A turn that succeeds leaves nothing to recover."""
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", False)
    fake_codex.write_text(json.dumps([*_codex_turn(), {"type": "exit", "code": 1}]))
    model = CodexModel("codex/gpt-5.5", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": TASK}]
    with pytest.raises(KISSError):
        model.generate()
    partial = model.take_partial_usage_response()
    assert model.extract_input_output_token_counts_from_response(partial) == _CODEX_COUNTS
    assert model.extract_cost_from_response(partial) == pytest.approx(
        calculate_cost("gpt-5.5", *_CODEX_COUNTS)
    )
    assert model.take_partial_usage_response() is None, "recovered once"

    fake_codex.write_text(json.dumps(_codex_turn()))
    model.generate()
    assert model.take_partial_usage_response() is None

    fake_codex.write_text(json.dumps([*_codex_turn(), {"type": "exit", "code": 1}]))
    agent = KISSAgent("codex failed turn")
    with pytest.raises(KISSError):
        agent.run(
            model_name="codex/gpt-5.5",
            prompt_template=TASK,
            is_agentic=False,
            verbose=False,
            model_config={"work_dir": str(tmp_path), "timeout": 30},
        )
    assert agent.total_tokens_used == sum(_CODEX_COUNTS)
    assert agent.budget_used == pytest.approx(calculate_cost("gpt-5.5", *_CODEX_COUNTS))


def test_codex_api_key_turn_on_an_unresolved_cli_default_model_warns_once_and_stays_free(
    fake_codex: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``codex/default`` whose default model the CLI did not report cannot
    be priced: it stays at the catalog's $0 with one warning per model
    instance."""
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", False)
    fake_codex.write_text(json.dumps(_codex_turn()))
    model = CodexModel("codex/default", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": TASK}]
    with caplog.at_level(logging.WARNING, logger="kiss.core.models.codex_model"):
        for _ in range(2):
            _text, response = model.generate()
            assert "priced_model" not in response
            assert model.extract_cost_from_response(response) is None
    warnings = [r for r in caplog.records if "no price for 'default'" in r.getMessage()]
    assert len(warnings) == 1
    assert model.extract_cost_from_response("not a dict") is None
    assert Path(f"{fake_codex}.asked").read_text() == "sk-openai-test\n", "asked once"


def test_codex_api_key_turn_on_the_cli_default_model_is_billed_at_that_model(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``codex/default`` runs the CLI's default model, which the app server
    reports: an API-billed turn costs what that model costs, a turn cut
    after ``turn.completed`` too, and a subscription turn never asks."""
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", False)
    fake_codex.with_suffix(".default").write_text("gpt-5.5")
    asked = Path(f"{fake_codex}.asked")
    fake_codex.write_text(json.dumps(_codex_turn()))
    expected = calculate_cost("gpt-5.5", *_CODEX_COUNTS)
    assert expected > 0
    assert _run_agent("codex/default", tmp_path).budget_used == pytest.approx(expected)
    assert asked.read_text() == "sk-openai-test\n"

    fake_codex.write_text(json.dumps([*_codex_turn(), {"type": "exit", "code": 1}]))
    model = CodexModel("codex/default", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": TASK}]
    with pytest.raises(KISSError):
        model.generate()
    partial = model.take_partial_usage_response()
    assert partial["priced_model"] == "gpt-5.5"
    assert model.extract_cost_from_response(partial) == pytest.approx(expected)

    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", True)
    monkeypatch.setattr(codex_model, "_default_model_cache", {})  # a lookup would ask again
    fake_codex.write_text(json.dumps(_codex_turn()))
    assert _run_agent("codex/default", tmp_path).budget_used == 0.0
    assert asked.read_text() == "sk-openai-test\n", "a subscription turn never asks"


# What the stand-in app server starts in "escaped-writer" mode, in a session of
# its own and with the server's stdout: once the server's pid file is gone it
# writes to that pipe and records whether anybody still held its read end.
_ESCAPED_WRITER = """
import os, pathlib, sys, time
pid_path = pathlib.Path(sys.argv[1])
give_up = time.monotonic() + 30
while pid_path.exists() and time.monotonic() < give_up:
    time.sleep(0.01)
try:
    os.write(1, b"late\\n")
    outcome = "written"
except BrokenPipeError:
    outcome = "broken pipe"
pid_path.with_suffix(".outcome").write_text(outcome)
"""

# A stand-in ``codex app-server``: records its pid, then answers the
# JSON-RPC lines on stdin as *mode* says until stdin closes.
_FAKE_APP_SERVER = """#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys, time
pathlib.Path({pid_path!r}).write_text(str(os.getpid()))
mode = {mode!r}
if mode == "exit":
    sys.exit(1)
if mode == "escaped-writer":
    subprocess.Popen([sys.executable, "-c", {writer!r}, {pid_path!r}], start_new_session=True)
if mode == "close-stdin":
    sys.stdin.readline()
    os.close(0)  # before answering: the client's next write breaks the pipe
    print(json.dumps({{"id": 1, "result": {{}}}}), flush=True)
    time.sleep(60)
for line in sys.stdin:
    rpc_id = json.loads(line).get("id")
    if mode in ("hang", "escaped-writer") or rpc_id is None:
        continue
    if (mode, rpc_id) == ("hang-on-list", 2):
        continue
    while (mode, rpc_id) == ("flood", 2):  # notifications without end, never the reply
        print(json.dumps({{"method": "notification"}}))
    default = [{{"id": "gpt-6.1-sol", "isDefault": True}}]
    if (mode, rpc_id) == ("same-chunk", 2):  # a notification and the reply in one write
        notice = json.dumps({{"method": "notification"}})
        reply = json.dumps({{"id": 2, "result": {{"data": default}}}})
        os.write(1, f"{{notice}}\\n{{reply}}\\n".encode())
        continue
    if (mode, rpc_id) == ("ok-at-eof", 2):  # the reply ends with EOF, not a line break
        sys.stdout.write(json.dumps({{"id": 2, "result": {{"data": default}}}}))
        sys.exit(0)
    if mode == "garbage":
        print("not json", flush=True)
        print(json.dumps({{"id": rpc_id, "result": "nope"}}), flush=True)
    elif rpc_id == 1:
        print("WARN noise on stdout", flush=True)
        print(json.dumps({{"method": "configWarning", "params": {{}}}}), flush=True)
        print(json.dumps({{"id": 1, "result": {{"userAgent": "fake"}}}}), flush=True)
    else:
        data = [{{"id": "gpt-6-astra", "isDefault": False}}]
        if mode == "ok":
            data.append({{"id": "gpt-6.1-sol", "isDefault": True}})
        print(json.dumps({{"id": rpc_id, "result": {{"data": data}}}}), flush=True)
"""


def _install_app_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> Path:
    """Put a fake ``codex app-server`` in *mode* first on PATH; return its pid file.

    Every mode is written to the same path, so the resolver's cache
    (keyed by the CLI path) sees one CLI whose behaviour changed."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    pid_path = tmp_path / f"app-server-{mode}.pid"
    install_cli_script(
        bin_dir / "codex",
        _FAKE_APP_SERVER.format(pid_path=str(pid_path), mode=mode, writer=_ESCAPED_WRITER),
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return pid_path


def _assert_reaped(pid_path: Path) -> None:
    """The fake server whose pid *pid_path* holds is gone (killed and reaped)."""
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_path.read_text()), 0)


def test_codex_default_model_asks_the_app_server_and_caches_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The resolver skips notifications and noise, returns the ``isDefault``
    model, kills the server, and reuses the answer per ``CODEX_HOME``."""
    monkeypatch.setattr(codex_model, "_default_model_cache", {})
    pid_path = _install_app_server(tmp_path, monkeypatch, "ok")
    env = {**os.environ, "CODEX_HOME": str(tmp_path / "home-a")}
    assert codex_model.codex_default_model(env) == "gpt-6.1-sol"
    _assert_reaped(pid_path)

    hang_pid_path = _install_app_server(tmp_path, monkeypatch, "hang")
    assert codex_model.codex_default_model(env, timeout=0.5) == "gpt-6.1-sol", "cached"
    assert not hang_pid_path.exists()
    # Another CODEX_HOME is another cache entry: the hanging server is
    # asked, and the resolver gives up at the deadline.
    started = time.monotonic()
    assert codex_model.codex_default_model({**env, "CODEX_HOME": "b"}, timeout=0.5) is None
    assert time.monotonic() - started < 10
    _assert_reaped(hang_pid_path)


@pytest.mark.parametrize(
    "mode", ["hang", "garbage", "no-default", "exit", "close-stdin", "flood"]
)
def test_codex_default_model_is_none_when_the_app_server_does_not_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A server that hangs, answers garbage, flags no default, dies,
    stops reading before the second request (a broken pipe), or answers
    it with notifications without end (they are not read past the
    deadline) yields ``None`` within the timeout, and the server is
    killed.  The failure is cached (briefly): a fixed server is not
    asked again yet."""
    monkeypatch.setattr(codex_model, "_default_model_cache", {})
    pid_path = _install_app_server(tmp_path, monkeypatch, mode)
    env = {**os.environ}
    started = time.monotonic()
    assert codex_model.codex_default_model(env, timeout=1.0) is None
    assert time.monotonic() - started < 10
    _assert_reaped(pid_path)
    ok_pid_path = _install_app_server(tmp_path, monkeypatch, "ok")
    assert codex_model.codex_default_model(env) is None, "failure cached"
    assert not ok_pid_path.exists()


@pytest.mark.parametrize(("mode", "rpc_id"), [("hang", 1), ("hang-on-list", 2)])
def test_codex_default_model_ends_on_a_stop_while_the_app_server_is_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, rpc_id: int
) -> None:
    """A Stop while the resolver waits for the answer to ``initialize`` or to
    ``model/list`` ends it with the stop error at once, not with ``None`` at its
    deadline (15 s later); the server is killed, and no failure is cached."""
    monkeypatch.setattr(codex_model, "_default_model_cache", {})
    pid_path = _install_app_server(tmp_path, monkeypatch, mode)
    env = {**os.environ}
    stop = threading.Event()
    outcome: list[Any] = []

    def resolve() -> None:
        stop_signal.set_thread_stop_event(stop)
        try:
            outcome.append(codex_model.codex_default_model(env))
        except KeyboardInterrupt as error:
            outcome.append(error)
        finally:
            stop_signal.set_thread_stop_event(None)

    def awaiting_that_answer(frame_locals: dict[str, Any]) -> bool:
        return bool(frame_locals["rpc_id"] == rpc_id)

    task = threading.Thread(target=resolve, daemon=True)
    with Pause(codex_model._await_rpc_result.__code__, awaiting_that_answer) as held:
        task.start()
        assert held.paused.wait(10), "the resolver never waited for that answer"
    time.sleep(0.3)  # released: inside the wait by now
    stop.set()
    task.join(10)
    assert not task.is_alive(), "the resolver waited for its deadline"
    assert isinstance(outcome[0], KeyboardInterrupt), outcome
    _assert_reaped(pid_path)
    _install_app_server(tmp_path, monkeypatch, "ok")
    assert codex_model.codex_default_model(env) == "gpt-6.1-sol", "the stop was cached as a failure"


def test_codex_default_model_takes_a_last_reply_that_eof_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server writes its ``model/list`` reply without a line break and exits: the
    reply, ended by EOF, is still read."""
    monkeypatch.setattr(codex_model, "_default_model_cache", {})
    pid_path = _install_app_server(tmp_path, monkeypatch, "ok-at-eof")
    assert codex_model.codex_default_model(dict(os.environ)) == "gpt-6.1-sol"
    _assert_reaped(pid_path)


def _the_reply_is_next(frame_locals: dict[str, Any]) -> bool:
    """Whether the resolver's reader resumes with the ``model/list`` reply next in line."""
    return any(b'"id": 2' in line for line in frame_locals.get("pending", ()))


@pytest.mark.parametrize("ending", ["stop", "deadline"])
def test_codex_default_model_takes_no_reply_after_a_stop_or_its_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """The server writes a notification and the ``model/list`` reply in one write, so
    one read takes both.  A Stop, or the deadline, that comes once the notification was
    taken ends the resolver without the reply: Stop and deadline are checked per line,
    not per read.  Nothing is cached after a Stop; after the deadline the failure is."""
    monkeypatch.setattr(codex_model, "_default_model_cache", {})
    pid_path = _install_app_server(tmp_path, monkeypatch, "same-chunk")
    stop = threading.Event()
    outcome: list[Any] = []
    timeout = 5.0

    def resolve() -> None:
        stop_signal.set_thread_stop_event(stop)
        try:
            outcome.append(codex_model.codex_default_model(dict(os.environ), timeout=timeout))
        except KeyboardInterrupt as error:
            outcome.append(error)
        finally:
            stop_signal.set_thread_stop_event(None)

    task = threading.Thread(target=resolve, daemon=True)
    started = time.monotonic()
    with Pause(codex_model._rpc_lines.__code__, _the_reply_is_next) as held:
        task.start()
        assert held.paused.wait(timeout), "the reader never held the reply"
        if ending == "stop":
            stop.set()
        else:
            # Past the resolver's deadline, which it set after *started*.
            time.sleep(max(0.0, started + timeout + 1.0 - time.monotonic()))
    task.join(10)
    assert not task.is_alive()
    _assert_reaped(pid_path)
    if ending == "stop":
        assert isinstance(outcome[0], KeyboardInterrupt), outcome
        assert codex_model._default_model_cache == {}
    else:
        assert outcome == [None], "a reply was taken past the deadline"


def test_codex_default_model_releases_a_pipe_an_escaped_descendant_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The app server started a process in a session of its own, which the
    kill of the server's group does not reach and which holds the server's
    stdout.  The resolver read that pipe with a plain read on a thread of
    its own: the thread, the pipe and every line the descendant wrote
    stayed for as long as the descendant ran.  The resolver now reads the
    pipe itself, against its deadline, and closes it: no thread is left,
    and the descendant's next write finds the pipe broken."""
    monkeypatch.setattr(codex_model, "_default_model_cache", {})
    pid_path = _install_app_server(tmp_path, monkeypatch, "escaped-writer")
    threads = set(threading.enumerate())
    assert codex_model.codex_default_model(dict(os.environ), timeout=0.5) is None
    left = set(threading.enumerate()) - threads
    _assert_reaped(pid_path)
    pid_path.unlink()  # the descendant writes now
    outcome = pid_path.with_suffix(".outcome")
    give_up = time.monotonic() + 10
    while not (outcome.exists() and outcome.read_text()) and time.monotonic() < give_up:
        time.sleep(0.01)
    assert not left, f"a reader was left on the pipe: {left}"
    assert outcome.read_text() == "broken pipe", "the resolver still held the pipe"


def test_codex_default_model_late_failure_keeps_a_concurrent_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two turns miss the cache together; the one that resolves the
    default caches it, and the other's later failure does not replace it."""
    monkeypatch.setattr(codex_model, "_default_model_cache", {})
    monkeypatch.setattr(codex_model, "find_codex_executable", lambda: "/fake/codex")
    release = threading.Event()
    calls: list[str] = []

    def query(path: str, env: dict[str, str], timeout: float) -> str | None:
        if not calls:
            calls.append("slow")
            release.wait(10)
            return None
        calls.append("fast")
        return "gpt-6.1-sol"

    monkeypatch.setattr(codex_model, "_query_default_model", query)
    results: list[str | None] = []
    slow = threading.Thread(target=lambda: results.append(codex_model.codex_default_model({})))
    slow.start()
    while not calls:
        time.sleep(0.01)
    assert codex_model.codex_default_model({}) == "gpt-6.1-sol"
    release.set()
    slow.join(10)
    assert results == ["gpt-6.1-sol"], "the late failure returns the cached answer"
    assert codex_model.codex_default_model({}) == "gpt-6.1-sol"
    assert calls == ["slow", "fast"], "served from the cache"


@pytest.mark.parametrize("at", ["call", "return"])
def test_codex_default_model_ends_the_app_server_on_a_stop_at_its_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: str
) -> None:
    """A Stop raised as the call that spawns the app-server returns to the
    resolver still kills and reaps the server and closes its pipes: the
    resolver holds the ``Popen`` from before the spawn, which runs inside
    the ``try`` that cleans up (it was a call ahead of that ``try``, whose
    result the Stop left unbound).  A Stop raised as that call starts
    finds no server to end."""
    monkeypatch.setattr(codex_model, "_default_model_cache", {})
    _install_app_server(tmp_path, monkeypatch, "hang")
    spawned: list[subprocess.Popen[bytes]] = []

    def stop_at_the_spawn(frame: FrameType, event: str, arg: Any) -> None:
        caller: FrameType | None = frame
        while caller and caller.f_code is not codex_model._query_default_model.__code__:
            caller = caller.f_back
        if caller and event == at and frame.f_code is processes.start_process_group.__code__:
            sys.setprofile(None)
            if at == "return":
                spawned.append(frame.f_locals["proc"])
            raise KeyboardInterrupt("stop")

    sys.setprofile(stop_at_the_spawn)
    try:
        with pytest.raises(KeyboardInterrupt, match="stop"):
            codex_model.codex_default_model(dict(os.environ))
    finally:
        sys.setprofile(None)
    assert len(spawned) == (at == "return")
    for server in spawned:
        assert server.stdin is not None and server.stdout is not None
        try:
            assert server.poll() is not None, "the app-server nobody reads must be ended"
            assert server.stdin.closed and server.stdout.closed
        finally:
            if server.poll() is None:
                processes.kill_process_tree(server)
                server.wait()


def test_codex_default_model_is_none_without_a_runnable_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ``codex`` anywhere, or one that cannot be executed: ``None``."""
    monkeypatch.setattr(codex_model, "_default_model_cache", {})
    monkeypatch.setattr(codex_model, "_UI_CANDIDATE_PATHS", ())
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert codex_model.codex_default_model(dict(os.environ)) is None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    install_cli_script(bin_dir / "codex", "#!/nonexistent/interpreter\n")
    monkeypatch.setenv("PATH", str(bin_dir))
    assert codex_model.codex_default_model(dict(os.environ)) is None


# --- Cost audit 2026-10-20 ----------------------------------------------


def test_cc_api_key_turn_with_a_helper_model_bills_the_cli_estimate(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``modelUsage`` naming two models (Haiku helper first) bills at the
    CLI's per-model ``total_cost_usd``, not the whole turn at Haiku's rate."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    model_usage = {
        "claude-haiku-4-5": {"inputTokens": 50, "costUSD": 0.0001},
        "claude-opus-4-5": {"inputTokens": 1000, "costUSD": 0.0899},
    }
    turn = _claude_turn(init_model="claude-opus-4-5", model_usage=model_usage, total_cost_usd=0.09)
    fake_claude.write_text(json.dumps(turn))
    agent = _run_agent("cc/opus", tmp_path)
    assert agent.budget_used == pytest.approx(0.09)


def test_cc_helper_model_does_not_replace_the_stream_model(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a CLI estimate a two-model turn prices at the stream's main
    model, never at whichever model ``modelUsage`` lists first."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    model_usage = {
        "claude-haiku-4-5": {"inputTokens": 50},
        "claude-opus-4-5": {"inputTokens": 1000},
    }
    turn = _claude_turn(init_model="claude-opus-4-5", model_usage=model_usage)
    fake_claude.write_text(json.dumps(turn))
    agent = _run_agent("cc/opus", tmp_path)
    assert agent.budget_used == pytest.approx(calculate_cost("claude-opus-4-5", *_CLAUDE_COUNTS))


def _save_codex_login(tmp_path: Path, auth: dict[str, Any]) -> None:
    """Write the ``auth.json`` ``codex login`` leaves under ``CODEX_HOME``."""
    home = tmp_path / "codex-home"
    home.mkdir(exist_ok=True)
    (home / "auth.json").write_text(json.dumps(auth))


def _without_key_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switch off with no API key in the environment or the settings."""
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", False)
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_ACCESS_TOKEN", raising=False)
    monkeypatch.setattr(DEFAULT_CONFIG, "OPENAI_API_KEY", "")


def test_codex_switch_off_with_a_saved_api_key_login_is_billed(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No key variable, but ``codex login --with-api-key`` saved one: the CLI
    bills that key per token, so the turn is API spend."""
    _without_key_variables(monkeypatch)
    _save_codex_login(tmp_path, {"auth_mode": "apikey", "OPENAI_API_KEY": "sk-saved"})
    fake_codex.write_text(json.dumps(_codex_turn()))
    agent = _run_agent("codex/gpt-5.5", tmp_path)
    assert agent.budget_used == pytest.approx(calculate_cost("gpt-5.5", *_CODEX_COUNTS))


def test_codex_saved_api_key_login_behind_an_access_token_is_free(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``CODEX_ACCESS_TOKEN`` in the child environment is read before the
    saved key, so the subscription pays."""
    _without_key_variables(monkeypatch)
    monkeypatch.setenv("CODEX_ACCESS_TOKEN", "tok")
    _save_codex_login(tmp_path, {"auth_mode": "apikey", "OPENAI_API_KEY": "sk-saved"})
    fake_codex.write_text(json.dumps(_codex_turn()))
    assert _run_agent("codex/gpt-5.5", tmp_path).budget_used == 0.0


def test_codex_switch_off_with_a_chatgpt_login_is_free(
    fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ChatGPT sign-in saved by ``codex login`` bills the plan."""
    _without_key_variables(monkeypatch)
    _save_codex_login(tmp_path, {"auth_mode": "chatgpt", "tokens": {"id_token": "x"}})
    fake_codex.write_text(json.dumps(_codex_turn()))
    assert _run_agent("codex/gpt-5.5", tmp_path).budget_used == 0.0


def _stop_on_token(token: str) -> None:
    """A token callback that behaves like the user pressing Stop."""
    raise KeyboardInterrupt


def _finish(result: str) -> str:
    """Finish the task with *result*."""
    return result


def test_turn_billed_when_the_tool_filter_flush_raises_after_generate(
    fake_claude: Path, fake_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lone ``{`` is held as a possible ``tool_calls`` block until the
    filter flushes it after generate() returned; Stop raises there, and
    the completed turn's usage is still recovered, exactly once."""
    monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", False)
    fake_codex.write_text(json.dumps(_codex_turn("{")))
    held = {"type": "assistant", "message": {"content": [{"type": "text", "text": "{"}]}}
    result = {"type": "result", "result": "{", "usage": _CLAUDE_USAGE, "total_cost_usd": 0.0}
    fake_claude.write_text(json.dumps([held, result]))
    config = {"work_dir": str(tmp_path), "timeout": 30}
    codex = CodexModel("codex/gpt-5.5", config, token_callback=_stop_on_token)
    claude = ClaudeCodeModel("cc/claude-opus-5-5", config, token_callback=_stop_on_token)
    cases = [
        (codex, _CODEX_COUNTS, calculate_cost("gpt-5.5", *_CODEX_COUNTS)),
        (claude, _CLAUDE_COUNTS, calculate_cost("claude-opus-5-5", *_CLAUDE_COUNTS)),
    ]
    for model, counts, cost in cases:
        model.conversation = [{"role": "user", "content": TASK}]
        with pytest.raises(KeyboardInterrupt):
            model.generate_and_process_with_tools({"finish": _finish})
        partial = model.take_partial_usage_response()
        assert model.extract_input_output_token_counts_from_response(partial) == counts
        assert model.extract_cost_from_response(partial) == pytest.approx(cost)
        assert model.take_partial_usage_response() is None, "recovered once"
