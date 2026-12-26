# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``@tool_schema``: a tool's declared JSON schema reaches the model.

The declared schema replaces the one derived from the signature and the
docstring, both in the native tool definitions a real ``KISSAgent.run``
sends to an OpenAI-protocol server (asserted on the wire) and in the text
catalog of tools built for models without native tool calling; the
function itself is unchanged and the model's arguments reach it as sent.
A tool marked ``unlisted`` is in neither, and still runs when called.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model import _build_text_based_tools_prompt
from kiss.core.tool_schema import (
    TOOL_SCHEMA_ATTR,
    declared_schema,
    is_unlisted,
    tool_schema,
    unlisted,
)
from kiss.tests.core.test_run_hooks import _serve, _tool_call_response

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "severity": {"type": "string", "enum": ["low", "high"], "description": "How bad."},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "line": {"type": "integer", "minimum": 1},
                },
                "required": ["file"],
                "additionalProperties": False,
            },
        },
        "note": {"type": "string"},
    },
    "required": ["severity", "findings"],
}

filed: list[dict[str, Any]] = []


@tool_schema(parameters=SCHEMA, description="File the findings.")
def file_report(severity: str, findings: list[dict[str, Any]], note: str = "") -> str:
    """Derived description, replaced by the declared one."""
    filed.append({"severity": severity, "findings": findings, "note": note})
    return f"filed {len(findings)}"


@tool_schema(parameters={"type": "object", "properties": {}})
def ping() -> str:
    """Answer pong."""
    return "pong"


@unlisted
def knock(times: int) -> str:
    """Knock on the door no request lists."""
    return f"knocked {times}"


def test_decorator_keeps_the_function_and_records_the_declaration() -> None:
    assert file_report.__name__ == "file_report"
    assert file_report("low", [], note="x") == "filed 0"
    assert declared_schema(file_report) == {
        "parameters": SCHEMA, "description": "File the findings."
    }
    assert declared_schema(ping) == {"parameters": {"type": "object", "properties": {}},
                                     "description": ""}
    assert declared_schema(test_decorator_keeps_the_function_and_records_the_declaration) is None
    assert getattr(file_report, TOOL_SCHEMA_ATTR)["parameters"] is SCHEMA
    assert knock.__name__ == "knock" and knock(3) == "knocked 3"
    assert is_unlisted(knock) and not is_unlisted(ping)


@pytest.mark.parametrize("bad", [{"type": "array"}, {"properties": {}}, ["type", "object"], None])
def test_a_schema_that_is_not_an_object_is_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="needs an object schema"):
        tool_schema(parameters=bad)  # type: ignore[arg-type]


def test_text_catalog_carries_the_declared_schema_whole() -> None:
    """The text catalog states the declared schema verbatim: nested constraints included."""
    catalog = _build_text_based_tools_prompt(
        {"file_report": file_report, "ping": ping, "knock": knock, "plain": _plain}
    )
    assert "knock" not in catalog
    # With nothing but unlisted tools there is no catalog: no call format, no rules.
    assert _build_text_based_tools_prompt({"knock": knock}) == ""
    assert (
        f"- **file_report**: File the findings.\n  Parameters (JSON schema): {json.dumps(SCHEMA)}"
        in catalog
    )
    assert '"line": {"type": "integer", "minimum": 1}' in catalog
    assert '"required": ["file"], "additionalProperties": false' in catalog
    assert (
        '- **ping**: Answer pong.\n  Parameters (JSON schema): {"type": "object", "properties": {}}'
        in catalog
    )
    # An undeclared tool keeps the catalog's signature-derived lines.
    assert "- **plain**: Echo a word.\n  Parameters:\n    - word (str)" in catalog


def _plain(word: str) -> str:
    """Echo a word."""
    return word


def _respond(turn: int, request: dict[str, Any]) -> dict[str, Any]:
    """Reply with a ``file_report`` call, a ``knock`` call, then ``finish``."""
    if turn == 0:
        findings = [{"file": "a.py"}, {"file": "b.py"}]
        return _tool_call_response("", "file_report", {"severity": "high", "findings": findings})
    if turn == 1:
        return _tool_call_response("", "knock", {"times": 2})
    return _tool_call_response("", "finish", {"result": "DONE"})


def test_declared_schema_is_what_the_model_receives_and_arguments_reach_the_tool() -> None:
    requests: list[dict[str, Any]] = []
    filed.clear()
    with _serve(_respond, requests) as base_url:
        result = KISSAgent("test-tool-schema").run(
            model_name="gpt-4o-mini",
            prompt_template="Review and file.",
            tools=[file_report, ping, knock],
            max_steps=4,
            max_budget=1.0,
            verbose=False,
            model_config={"base_url": base_url, "api_key": "sk-test"},
        )
    assert result == "DONE"
    tools = {t["function"]["name"]: t["function"] for t in requests[0]["tools"]}
    # An unlisted tool is in no request, and runs when the model calls it all the same.
    assert sorted(tools) == ["file_report", "finish", "ping"]
    assert requests[0]["tools"] == requests[1]["tools"] == requests[2]["tools"]
    assert requests[2]["messages"][-1]["role"] == "tool"
    assert "knocked 2" in requests[2]["messages"][-1]["content"]
    assert tools["file_report"]["parameters"] == SCHEMA
    assert tools["file_report"]["description"] == "File the findings."
    assert tools["ping"] == {
        "name": "ping", "description": "Answer pong.",
        "parameters": {"type": "object", "properties": {}},
    }
    # A tool without a declaration keeps the derived schema.
    assert tools["finish"]["parameters"]["properties"]["result"]["type"] == "string"
    assert filed == [{"severity": "high", "findings": [{"file": "a.py"}, {"file": "b.py"}],
                      "note": ""}]
