# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Sorcar ``decide`` tool.

The tool lets a running agent classify, route or score text through
:meth:`kiss.core.models.decisions_model.DecisionsModel.decide`.  A local
HTTP server plays OpenRouter's ``/alpha/decisions`` endpoint with the
response shapes recorded from the live service, so the tool, its question
parsing, its output rendering and its task-cost attribution are all driven
over a real socket against a real :class:`SorcarAgent`.  One live test
(skipped without ``OPENROUTER_API_KEY``) confirms the wire format against
OpenRouter itself.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from kiss.agents.sorcar.decide_tool import (
    DEFAULT_DECISIONS_MODEL,
    decisions_tool_available,
    format_decision,
    make_decide_tool,
    parse_questions,
)
from kiss.agents.sorcar.mcp_servers import _RESERVED_TOOL_NAMES
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core import config as config_module
from kiss.core.kiss_error import KISSError
from kiss.core.locked import locked_call
from kiss.core.models.decisions_model import DecisionsModel
from kiss.core.models.model_info import calculate_cost, model
from kiss.tests.lock_injection import inject
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome
from kiss.tests.server.pause import Pause, any_call

LIVE_ANSWERS: dict[str, Any] = {
    "is_bug": {"type": "noul", "noul": 0.97},
    "route": {
        "type": "choice",
        "choice": "support",
        "probabilities": {"billing": 0.02, "support": 0.96, "sales": 0.02},
        "confidence": 0.94,
    },
    "urgency": {
        "type": "score",
        "score": 2.3,
        "legend": {"0": "can wait a week", "1": "this week", "2": "today", "3": "right now"},
        "probabilities": {"0": 0, "1": 0.1, "2": 0.5, "3": 0.4},
        "confidence": 0.7,
    },
}

QUESTIONS_JSON = json.dumps(
    {
        "is_bug": {"type": "noul", "instructions": "Does the message report a software bug?"},
        "route": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "payments and invoices",
                "support": "product help",
                "sales": "pricing and upgrades",
            },
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is the message?",
            "criteria": ["can wait a week", "this week", "today", "right now"],
        },
    }
)

STATE = "The export button crashes the app every time I click it; I need the report today."


class _DecisionsHandler(BaseHTTPRequestHandler):
    """A ``/alpha/decisions`` endpoint; the ``state`` string picks the scenario."""

    requests: list[dict[str, Any]] = []
    #: A ``held-charged:<cost>`` request is answered once this is set (60 s at most);
    #: :func:`_decisions_server` sets it, a test clears it to hold a reply.
    release = threading.Event()
    timeout = 30  # a client that stops sending cannot hold a handler thread for ever

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, D102
        return

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = json.loads(self.rfile.read(length))
        _DecisionsHandler.requests.append({"path": self.path, "body": body})
        if body.get("state") == "bad-request":
            payload = {"error": {"message": "Model x does not exist", "code": 400}}
            self._send(400, payload)
        elif body.get("state") == "no-usage":
            self._send(200, {"model": "typesafe/jev-1.13-20260917", "answers": LIVE_ANSWERS})
        elif body.get("state") == "no-answers-charged":
            self._send(200, {
                "model": "typesafe/jev-1.13-20260917",
                "usage": {"input_tokens": 123, "output_tokens": 0, "cost": 0.0123},
            })
        elif body.get("state", "").startswith("held-charged:"):
            _DecisionsHandler.release.wait(60)
            cost = float(body["state"].split(":")[1])
            usage = {"input_tokens": int(100 * cost), "output_tokens": 0, "cost": cost}
            self._send(200, {"model": "typesafe/jev-1.13-20260917", "usage": usage})
        elif body.get("state", "").startswith("usage:"):  # answers with that JSON as its usage
            usage = json.loads(body["state"].removeprefix("usage:"))
            self._send(200, {"model": "t", "answers": LIVE_ANSWERS, "usage": usage})
        else:
            self._send(
                200,
                {
                    "model": "typesafe/jev-1.13-20260917",
                    "answers": LIVE_ANSWERS,
                    "usage": {"input_tokens": 410, "output_tokens": 71, "cost": 1.722e-05},
                    "id": "gen-dec-test",
                    "provider": "TypeSafe",
                },
            )

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@contextmanager
def _decisions_server() -> Iterator[str]:
    """Serve :class:`_DecisionsHandler` on a free port; yield the API root.

    On exit every request thread is joined (``server_close`` joins the
    non-daemon ones), so none appends to the next server's request log.
    """
    server = ThreadingHTTPServer(("127.0.0.1", 0), _DecisionsHandler)
    server.daemon_threads = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _DecisionsHandler.requests = []
    _DecisionsHandler.release.set()
    try:
        yield f"http://127.0.0.1:{server.server_port}/api"
    finally:
        _DecisionsHandler.release.set()  # a reply a failed test left held
        server.shutdown()
        server.server_close()
        thread.join(10)


def _tool_names(tools: list[Any]) -> list[str]:
    return [t.__name__ for t in tools if callable(t)]


def _find_tool(tools: list[Any], name: str) -> Any:
    for tool in tools:
        if callable(tool) and tool.__name__ == name:
            return tool
    raise AssertionError(f"Tool {name!r} not found in {_tool_names(tools)}")


def _make_agent() -> SorcarAgent:
    agent = SorcarAgent("test-decide-tool")
    agent._use_web_tools = False
    return agent


# --------------------------------------------------------------------------
# parse_questions
# --------------------------------------------------------------------------


def test_parse_questions_normalises_every_type() -> None:
    parsed = parse_questions(QUESTIONS_JSON)
    assert parsed["is_bug"] == {
        "type": "noul",
        "instructions": "Does the message report a software bug?",
    }
    assert parsed["route"]["type"] == "choice"
    assert parsed["route"]["criteria"] == {
        "billing": "payments and invoices",
        "support": "product help",
        "sales": "pricing and upgrades",
    }
    assert parsed["urgency"] == {
        "type": "score",
        "instructions": "How urgent is the message?",
        "criteria": ["can wait a week", "this week", "today", "right now"],
    }


def test_parse_questions_choice_list_becomes_id_mapping() -> None:
    parsed = parse_questions(
        '{"kind": {"type": "choice", "instructions": "Kind?", "criteria": ["a", "b"]}}'
    )
    assert parsed["kind"]["criteria"] == {"a": "a", "b": "b"}


def test_questions_short_of_a_closing_brace_are_refused_not_completed() -> None:
    """A text short of a closing brace is refused as written, before any request.

    Review of 2026-11-11 (S6, finding 1): completing such a text with
    braces at its end nested the second question of ``interior`` in the
    first, and the first was asked alone.  Each of the 33 ``decide``
    calls the task history shows refused lacked one closing brace at its
    end: the refusal now says so, and a question nested in another one
    (``interior`` with the brace added at its end) is refused as well.
    So is a text nested past the JSON decoder's depth.
    """
    interior = ('{"first":{"type":"noul","instructions":"First?","second":'
                '{"type":"noul","instructions":"Second?"}}')
    ends_open = (". The text ends there, before its JSON does: a closing brace is probably "
                 "missing (every question, every criteria object and the questions object "
                 "itself needs its own).")
    as_object: Any = json.loads(QUESTIONS_JSON)
    with _decisions_server() as base_url:
        decide = make_decide_tool(None, model_config={"base_url": base_url, "api_key": "test-key"})
        for text in (interior, QUESTIONS_JSON[:-1], QUESTIONS_JSON[:-2], QUESTIONS_JSON[:-3]):
            assert decide(STATE, text) == (
                "Error: questions is not valid JSON: Expecting ',' delimiter: line 1 column "
                f"{len(text) + 1} (char {len(text)}){ends_open}")
        assert decide(STATE, interior + "}") == (
            "Error: Question 'first' takes only 'type', 'instructions' and 'criteria', not "
            "'second' (another question nested in it? Then the closing brace of 'first' is "
            "missing before it)")
        assert decide(STATE, as_object) == (
            "Error: questions is not valid JSON: the JSON object must be str, bytes or "
            "bytearray, not dict")
        # Text nested past the decoder's depth: its RecursionError is no ValueError and
        # used to escape the tool.
        deep = "[" * 100_000
        for text in (deep, '{"q": {"type": "noul", "instructions": "x", "criteria": ' + deep):
            out = decide(STATE, text)
            assert out.startswith("Error: questions is not valid JSON: ")
            assert out.endswith(" while decoding a JSON array from a unicode string")
        assert _DecisionsHandler.requests == []
    # A fault before the end is shown by the text it follows; one at the very start of the
    # text by the decoder's message alone.
    for text, fault in (
        ('{"q": {"type": "noul" "instructions": "x"}}',
         "Expecting ',' delimiter: line 1 column 23 (char 22). Decoding stopped after "
         "'{\"q\": {\"type\": \"noul\" '."),
        ('{"q": {"type": "noul", "instructions": "x"}}}',
         "Extra data: line 1 column 45 (char 44). Decoding stopped after "
         "': {\"type\": \"noul\", \"instructions\": \"x\"}}'."),
        ("not json", "Expecting value: line 1 column 1 (char 0)"),
        ("  ", "Expecting value: line 1 column 3 (char 2)"),
    ):
        with pytest.raises(KISSError) as excinfo:
            parse_questions(text)
        assert excinfo.value.args[0] == f"questions is not valid JSON: {fault}"


@pytest.mark.parametrize(
    ("questions", "fragment"),
    [
        ("not json", "not valid JSON"),
        ("[]", "non-empty JSON object"),
        ("{}", "non-empty JSON object"),
        ('{"q": "noul"}', "must be a JSON object"),
        ('{"q": {"type": "yesno", "instructions": "x"}}', "expected one of noul, choice, score"),
        ('{"q": {"instructions": "x"}}', "expected one of noul, choice, score"),
        ('{"q": {"kind": "noul", "instructions": "x", "note": 1}}', "not 'kind', 'note' ("),
        ('{"q": {"type": "noul"}}', "non-empty 'instructions'"),
        ('{"q": {"type": "noul", "instructions": "  "}}', "non-empty 'instructions'"),
        ('{"q": {"type": "choice", "instructions": "x"}}', "choice question 'q' needs"),
        ('{"q": {"type": "choice", "instructions": "x", "criteria": []}}', "choice question"),
        ('{"q": {"type": "choice", "instructions": "x", "criteria": "a"}}', "choice question"),
        ('{"q": {"type": "score", "instructions": "x", "criteria": {"0": "a"}}}', "score question"),
        ('{"q": {"type": "score", "instructions": "x", "criteria": ["only"]}}', "at least two"),
        # Shapes the live endpoint rejects with HTTP 400 must be caught locally.
        ('{"": {"type": "noul", "instructions": "x"}}', "names must be non-empty"),
        ('{"q": {"type": "choice", "instructions": "x", "criteria": [1, 2]}}', "choice question"),
        ('{"q": {"type": "choice", "instructions": "x", "criteria": [["a"], "b"]}}', "choice"),
        ('{"q": {"type": "choice", "instructions": "x", "criteria": ["a", ""]}}', "choice"),
        (
            '{"q": {"type": "choice", "instructions": "x", "criteria": {"a": 3, "b": false}}}',
            "choice question",
        ),
        ('{"q": {"type": "choice", "instructions": "x", "criteria": {"": "blank id"}}}', "choice"),
        ('{"q": {"type": "score", "instructions": "x", "criteria": [0, 1]}}', "non-empty rubric"),
        ('{"q": {"type": "score", "instructions": "x", "criteria": ["low", " "]}}', "rubric"),
    ],
)
def test_parse_questions_rejects_malformed_input(questions: str, fragment: str) -> None:
    with pytest.raises(KISSError) as excinfo:
        parse_questions(questions)
    assert fragment in str(excinfo.value)


@pytest.mark.parametrize(
    "questions",
    [
        '{"q": {"type": "choice", "instructions": "x", "criteria": [1, 2]}}',
        '{"q": {"type": "choice", "instructions": "x", "criteria": [["a"], "b"]}}',
        '{"": {"type": "noul", "instructions": "x"}}',
    ],
)
def test_decide_tool_returns_error_text_for_bad_criteria_without_a_request(
    questions: str,
) -> None:
    with _decisions_server() as base_url:
        decide = make_decide_tool(
            _make_agent(), model_config={"base_url": base_url, "api_key": "test-key"}
        )
        result = decide(STATE, questions)
    assert result.startswith("Error: ")
    assert _DecisionsHandler.requests == []


# --------------------------------------------------------------------------
# format_decision
# --------------------------------------------------------------------------


def _decisions_model() -> DecisionsModel:
    """The catalog's default decisions model (no request is made)."""
    decisions_model = model(DEFAULT_DECISIONS_MODEL)
    assert isinstance(decisions_model, DecisionsModel)
    return decisions_model


def test_format_decision_bills_openrouter_reported_cost_and_reports_served_model() -> None:
    """``usage.cost`` is what OpenRouter charged for the SERVED model; the
    catalog entry of the requested name is only a fallback."""
    response = {
        "model": "typesafe/jev-1.13-20260917",
        "answers": LIVE_ANSWERS,
        "usage": {"input_tokens": 410, "output_tokens": 71, "cost": 2.5e-05},
    }
    text, cost, tokens = format_decision(_decisions_model(), response)
    rendered = json.loads(text)
    assert rendered["answers"] == LIVE_ANSWERS
    assert rendered["model"] == "typesafe/jev-1.13-20260917"
    assert rendered["usage"] == {"input_tokens": 410, "output_tokens": 71, "cost_usd": cost}
    assert cost == 2.5e-05
    assert cost != calculate_cost(DEFAULT_DECISIONS_MODEL, 410, 71) > 0
    assert tokens == 481


def test_format_decision_prices_from_catalog_when_no_cost_is_reported() -> None:
    response: dict[str, Any] = {
        "model": "typesafe/jev-1.13-20260917",
        "answers": LIVE_ANSWERS,
        "usage": {"input_tokens": 410, "output_tokens": 71},
    }
    _text, cost, tokens = format_decision(_decisions_model(), response)
    assert cost == calculate_cost(DEFAULT_DECISIONS_MODEL, 410, 71) > 0
    assert tokens == 481
    response["usage"]["cost"] = "1.7e-05"
    assert format_decision(_decisions_model(), response)[1] == cost


def test_format_decision_without_usage_is_free_and_falls_back_to_catalog_name() -> None:
    text, cost, tokens = format_decision(_decisions_model(), {"answers": LIVE_ANSWERS})
    rendered = json.loads(text)
    assert rendered["model"] == DEFAULT_DECISIONS_MODEL
    assert rendered["usage"] == {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    assert (cost, tokens) == (0.0, 0)


# --------------------------------------------------------------------------
# make_decide_tool over a real socket
# --------------------------------------------------------------------------


def test_decide_tool_answers_and_attributes_spend_to_agent() -> None:
    agent = _make_agent()
    budget_before = agent.budget_used
    tokens_before = agent.total_tokens_used
    steps_before = agent.total_steps
    with _decisions_server() as base_url:
        decide = make_decide_tool(
            agent, model_config={"base_url": base_url, "api_key": "test-key"}
        )
        result = decide(STATE, QUESTIONS_JSON)
    rendered = json.loads(result)
    assert rendered["answers"]["route"]["choice"] == "support"
    assert rendered["answers"]["is_bug"]["noul"] == 0.97
    assert rendered["answers"]["urgency"]["score"] == 2.3
    assert rendered["model"] == "typesafe/jev-1.13-20260917"
    # The endpoint's ``usage.cost`` is the bill; the catalog rate is not used.
    expected_cost = 1.722e-05
    assert rendered["usage"]["cost_usd"] == expected_cost
    # The wire request carries the un-prefixed model id and the normalised questions.
    [request] = _DecisionsHandler.requests
    assert request["path"] == "/api/alpha/decisions"
    assert request["body"]["model"] == "~typesafe/jev-latest"
    assert request["body"]["state"] == STATE
    assert request["body"]["questions"] == parse_questions(QUESTIONS_JSON)
    # Spend folds into the task's accounting; no agent step is charged.
    assert agent.budget_used == pytest.approx(budget_before + expected_cost)
    assert agent.total_tokens_used == tokens_before + 481
    assert agent.total_steps == steps_before


def test_decide_tool_without_agent_skips_attribution() -> None:
    with _decisions_server() as base_url:
        decide = make_decide_tool(
            None, model_config={"base_url": base_url, "api_key": "test-key"}
        )
        rendered = json.loads(decide(STATE, QUESTIONS_JSON))
    assert rendered["answers"] == LIVE_ANSWERS


def test_decide_tool_free_response_leaves_accounting_untouched() -> None:
    agent = _make_agent()
    budget_before, tokens_before = agent.budget_used, agent.total_tokens_used
    with _decisions_server() as base_url:
        decide = make_decide_tool(
            agent, model_config={"base_url": base_url, "api_key": "test-key"}
        )
        rendered = json.loads(decide("no-usage", QUESTIONS_JSON))
    assert rendered["usage"]["cost_usd"] == 0.0
    assert (agent.budget_used, agent.total_tokens_used) == (budget_before, tokens_before)


def test_decide_tool_reports_http_errors_as_text() -> None:
    agent = _make_agent()
    with _decisions_server() as base_url:
        decide = make_decide_tool(
            agent, model_config={"base_url": base_url, "api_key": "test-key"}
        )
        result = decide("bad-request", QUESTIONS_JSON)
    assert result.startswith("Error: Decisions request failed (HTTP 400 Bad Request)")
    assert "Model x does not exist" in result


def test_decide_tool_bills_a_charged_reply_without_answers() -> None:
    """October 2026 audit: the error path dropped the usage of a charged 2xx reply."""
    agent = _make_agent()
    budget_before, tokens_before = agent.budget_used, agent.total_tokens_used
    with _decisions_server() as base_url:
        decide = make_decide_tool(
            agent, model_config={"base_url": base_url, "api_key": "test-key"}
        )
        result = decide("no-answers-charged", QUESTIONS_JSON)
        assert result.startswith("Error: Decisions response has no 'answers' object")
        assert agent.budget_used == pytest.approx(budget_before + 0.0123)
        assert agent.total_tokens_used == tokens_before + 123
        # The slot was consumed: a later successful call bills only itself.
        decide(STATE, QUESTIONS_JSON)
    assert agent.budget_used == pytest.approx(budget_before + 0.0123 + 1.722e-05)
    assert agent.total_tokens_used == tokens_before + 123 + 481


_BYOK_COST = {"cost": 3e-06, "is_byok": True, "cost_details": {"upstream_inference_cost": 5e-05}}


@pytest.mark.parametrize(
    ("cost_fields", "expected"),
    [
        # BYOK: ``cost`` is OpenRouter's fee only; the provider's own bill is spend too.
        (_BYOK_COST, 5.3e-05),
        ({**_BYOK_COST, "cost_details": None}, 3e-06),
        ({**_BYOK_COST, "is_byok": False}, 3e-06),
        ({"cost": 0}, 0.0),
        # A cost that is no amount, or none at all: the catalog prices the tokens.
        *(({"cost": cost}, None) for cost in (-1, float("nan"), float("inf"), True, "3e-06")),
        ({}, None),
    ],
)
def test_decide_tool_charges_the_whole_reported_cost_or_the_catalog_price(
    cost_fields: dict[str, Any], expected: float | None
) -> None:
    """December 2026 audit: a BYOK call was charged OpenRouter's fee alone, a negative
    cost refunded the task and a ``NaN`` cost made its spend ``NaN``, which no budget stops."""
    agent = _make_agent()
    budget_before, tokens_before = agent.budget_used, agent.total_tokens_used
    usage = {"input_tokens": 1000, "output_tokens": 1, **cost_fields}
    with _decisions_server() as base_url:
        decide = make_decide_tool(agent, model_config={"base_url": base_url, "api_key": "test-key"})
        rendered = json.loads(decide("usage:" + json.dumps(usage), QUESTIONS_JSON))
    catalog_price = calculate_cost(DEFAULT_DECISIONS_MODEL, 1000, 1)
    assert catalog_price > 0
    if expected is None:
        expected = catalog_price
    else:
        assert expected != pytest.approx(catalog_price)  # a report, not the fallback
    assert rendered["usage"]["cost_usd"] == pytest.approx(expected)
    assert agent.budget_used == pytest.approx(budget_before + expected)
    assert agent.total_tokens_used == tokens_before + 1001


def test_decide_tool_rejects_malformed_questions_before_any_request() -> None:
    with _decisions_server() as base_url:
        decide = make_decide_tool(
            _make_agent(), model_config={"base_url": base_url, "api_key": "test-key"}
        )
        result = decide(STATE, '{"q": {"type": "maybe", "instructions": "x"}}')
    assert result.startswith("Error: Question 'q' has type 'maybe'")
    assert _DecisionsHandler.requests == []


class _Spend:
    """An ``on_usage`` callback that keeps what it was called with."""

    def __init__(self) -> None:
        self.calls: list[tuple[float, int]] = []

    def __call__(self, cost: float, tokens: int) -> None:
        self.calls.append((cost, tokens))


def _call(decide: Callable[[str, str], str], state: str, replies: list[str]) -> None:
    """Thread target: one call of the tool, its reply (or the Stop that ended it) kept."""
    try:
        replies.append(decide(state, QUESTIONS_JSON))
    except KeyboardInterrupt:
        replies.append("stopped")


def _requests(count: int, seconds: float) -> bool:
    """Whether the server has received *count* requests, waiting *seconds* at most."""
    deadline = time.monotonic() + seconds
    while len(_DecisionsHandler.requests) < count and time.monotonic() < deadline:
        time.sleep(0.01)
    return len(_DecisionsHandler.requests) >= count


def _contends(thread: threading.Thread, lock: Any, seconds: float) -> bool:
    """Whether *thread* is in ``locked_call``'s acquire loop for *lock*, waiting *seconds* at most.

    The caller holds *lock* on another thread for the whole wait, so every
    slice the waiter is seen taking fails: the acquisition is contested.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        frame = sys._current_frames().get(thread.ident or 0)
        if (
            frame is not None
            and frame.f_code is locked_call.__code__
            and frame.f_locals.get("lock") is lock
            and "wait" in frame.f_locals
        ):
            return True
        time.sleep(0.01)
    return False


def _join_all(threads: list[threading.Thread]) -> None:
    """Join every started thread of *threads* and check that each ended."""
    for thread in threads:
        if thread.ident is not None:
            thread.join(15)
    assert not any(thread.is_alive() for thread in threads)


def test_concurrent_calls_of_one_tool_each_keep_their_own_charged_reply() -> None:
    """Audit 2026-11-10 (B/S3-F3): the tool's one model keeps one charged-but-rejected reply
    at a time, and of two calls at once one could overwrite the other's before it was read
    back, losing its cost.  The calls of one tool take turns."""
    spend = _Spend()
    replies: list[str] = []
    stopped: list[str] = []
    with _decisions_server() as base_url:
        decide = make_decide_tool(
            None, model_config={"base_url": base_url, "api_key": "test-key"}, on_usage=spend
        )
        # two charged replies without answers, the first call held as it is about to read its
        # own back: the second, which takes its turn while the first is held, waits for it
        # instead of putting its reply in the same place
        one, two = (
            threading.Thread(target=_call, args=(decide, f"held-charged:{cost}", replies))
            for cost in (1, 2)
        )
        lock = inspect.getclosurevars(decide).nonlocals["lock"]
        try:
            with Pause(DecisionsModel.take_partial_usage_response.__code__, any_call) as held:
                one.start()
                assert held.paused.wait(15)
                two.start()
                assert _contends(two, lock, 15)
        finally:
            _join_all([one, two])
        assert [reply[:6] for reply in replies] == ["Error:"] * 2
        assert sorted(spend.calls) == [(1.0, 100), (2.0, 200)]
        # while a call is unanswered, malformed questions are refused at once and charge
        # nothing, and a Stop reaches a call waiting for its turn, which then holds nothing
        _DecisionsHandler.release.clear()
        first = threading.Thread(target=_call, args=(decide, "held-charged:4", replies))
        waiter = threading.Thread(target=_call, args=(decide, STATE, stopped))
        try:
            first.start()
            assert _requests(3, 15)
            assert decide(STATE, "not json").startswith("Error:") and len(spend.calls) == 2
            waiter.start()
            assert _contends(waiter, lock, 15)  # at its turn while the first holds it
            inject(waiter)  # lands in a failed acquisition slice, or after it
            waiter.join(15)
        finally:
            _DecisionsHandler.release.set()
            _join_all([first, waiter])
        assert stopped == ["stopped"] and decide(STATE, QUESTIONS_JSON).startswith("{")
    assert sorted(spend.calls)[0] == (1.722e-05, 481) and sorted(spend.calls)[3] == (4.0, 400)
    assert len(spend.calls) == 4


def test_make_decide_tool_refuses_non_decisions_model() -> None:
    with pytest.raises(KISSError, match="is not a decisions model"):
        make_decide_tool(None, model_name="gpt-5.5")


# --------------------------------------------------------------------------
# Agent wiring
# --------------------------------------------------------------------------


def test_decide_tool_schema_exposes_both_arguments() -> None:
    decide = make_decide_tool(None, model_config={"api_key": "test-key"})
    schema = model(DEFAULT_DECISIONS_MODEL)._function_to_openai_tool(decide)["function"]
    assert schema["name"] == "decide"
    assert "Classify, route or score text" in schema["description"]
    assert schema["parameters"]["required"] == ["state", "questions"]
    questions_doc = schema["parameters"]["properties"]["questions"]["description"]
    assert '"type": "noul"|"choice"|"score"' in questions_doc
    assert "Example:" in questions_doc


@pytest.fixture
def jev_home() -> Iterator[IsolatedKissHome]:
    """An isolated ``KISS_HOME`` whose settings have "Use Jev" ticked."""
    isolated = IsolatedKissHome("kiss-decide-tool-")
    isolated.write_config(classify_with_decisions=True)
    try:
        yield isolated
    finally:
        isolated.cleanup()


def test_agent_offers_decide_when_setting_on_and_key_configured(
    jev_home: IsolatedKissHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", "test-key")
    assert decisions_tool_available()
    tools = _make_agent()._get_tools()
    decide = _find_tool(tools, "decide")
    assert _tool_names(tools).count("decide") == 1
    # The registered tool validates locally, without a key-consuming request.
    assert decide(STATE, "not json").startswith("Error: questions is not valid JSON")


def test_agent_hides_decide_without_openrouter_key(
    jev_home: IsolatedKissHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", "")
    assert not decisions_tool_available()
    assert "decide" not in _tool_names(_make_agent()._get_tools())


def test_agent_hides_decide_when_use_jev_setting_is_off(
    jev_home: IsolatedKissHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unticking "Use Jev" removes the tool even with a key: the setting is the switch.

    The regression: the tool was offered on the key alone, so an agent kept
    classifying with Jev after the user had turned the setting off.
    """
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", "test-key")
    assert decisions_tool_available()
    jev_home.write_config(classify_with_decisions=False)
    assert not decisions_tool_available()
    for profile in ("", "review"):
        agent = _make_agent()
        agent._tool_profile_name = profile
        assert "decide" not in _tool_names(agent._get_tools())
    # Ticking it again offers the tool to the next run, no restart needed.
    jev_home.write_config(classify_with_decisions=True)
    assert "decide" in _tool_names(_make_agent()._get_tools())


def test_use_jev_setting_defaults_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh config has no ``classify_with_decisions`` key: Jev is on by default."""
    isolated = IsolatedKissHome("kiss-decide-tool-default-")
    try:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", "test-key")
        assert decisions_tool_available()
        assert "decide" in _tool_names(_make_agent()._get_tools())
    finally:
        isolated.cleanup()


def test_decide_is_reserved_against_mcp_name_collisions() -> None:
    assert "decide" in _RESERVED_TOOL_NAMES


# --------------------------------------------------------------------------
# Live
# --------------------------------------------------------------------------


@pytest.mark.live_api
@pytest.mark.skipif(not os.getenv("OPENROUTER_API_KEY"), reason="OPENROUTER_API_KEY not set")
def test_decide_tool_live_against_openrouter() -> None:
    """A live decision answers every question and charges the agent exactly its reported usage."""
    agent = _make_agent()
    budget_before = agent.budget_used
    tokens_before = agent.total_tokens_used
    decide = make_decide_tool(agent)
    rendered = json.loads(decide(STATE, QUESTIONS_JSON))
    assert set(rendered["answers"]) == {"is_bug", "route", "urgency"}
    assert rendered["answers"]["is_bug"]["noul"] > 0.5
    assert rendered["answers"]["route"]["choice"] in {"billing", "support", "sales"}
    assert 0 <= rendered["answers"]["urgency"]["score"] <= 3
    usage = rendered["usage"]
    assert usage["input_tokens"] > 0
    assert agent.budget_used == pytest.approx(budget_before + usage["cost_usd"])
    assert agent.total_tokens_used == (
        tokens_before + usage["input_tokens"] + usage["output_tokens"]
    )
