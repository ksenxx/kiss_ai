# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The ``summary`` cache lever: the provider's small model writes the 10-step summaries.

Real ``SorcarAgent`` runs against scripted local servers.  The task's
model and the small model reach the same local endpoint, as they reach
the same provider: the Anthropic stand-in answers a request without
tools (the summary writer's) from a list of its own, the other servers
with the body scripted at its place.  A run that starts on a model
registered at an endpoint of its own, or on a Gemini model, keeps its
``summary`` tool, so the task moves to such a model with ``set_model``.
Every stand-in knows who sent a request: the Anthropic one records the
key, the gateway refuses a request without its own.

Not reachable without a test double, so not covered by a run: a ``cc/``
or ``codex/`` model (a subscription CLI answers nothing a test
scripted) and an ``openrouter/`` one (its URL is fixed);
``small_model_for`` is asked about them directly.  Not staged by a run
either, because no server can time it reliably: a task model that
holds no SDK client when its summary is due (its tenth reply has to
land while the deadline's abort of that very request runs).  The
writer is bound to such a model directly, as ``StepSummaries`` binds
it.
"""

from __future__ import annotations

import gc
import io
import json
import shlex
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.seas.base.base_sea import SUMMARY_DUE_NOTE, BaseSea
from kiss.agents.seas.merge.merge_sea import MergeSea
from kiss.agents.sorcar import step_summaries
from kiss.agents.sorcar.handoff_digest import SUMMARY_NOTE_HEAD
from kiss.agents.sorcar.sea_commands import evaluate_sea
from kiss.agents.sorcar.sorcar_agent import SUMMARY_RULES, SorcarAgent, summary
from kiss.agents.sorcar.step_summaries import small_model_for
from kiss.core import stop_signal
from kiss.core.config import DEFAULT_CONFIG, agents_md_path
from kiss.core.context_compaction import STUB_PREFIX
from kiss.core.kiss_error import BudgetExceededError
from kiss.core.llm_reply import LLMReply
from kiss.core.models import model_info
from kiss.core.models.model_info import delete_custom_model, get_model_prices, save_custom_model
from kiss.core.printer import Printer
from kiss.core.tool_verdict import ALLOW, Verdict, end_run
from kiss.server.json_printer import JsonPrinter
from kiss.tests.agents.sorcar import local_model_server as chat_server
from kiss.tests.conftest import IS_WINDOWS
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.models import gemini_sse_harness as gemini
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer

TASK_MODEL = "claude-sonnet-5-5"
SMALL_MODEL = "claude-haiku-5-5"
SUMMARY = "- Ran `echo 1` to `echo 10`; each printed its number."
NOTE = SUMMARY_NOTE_HEAD + SUMMARY
TASK = "Run echo 1 to echo 12, one Bash call each, then finish."
SMALL_CALL_COST = 0.00012
"""What a scripted answer of the small model costs: 900 tokens in, 60 out."""
HOOKS = ("system_prompt_hook", "tools_hook", "llm_call_hook", "tool_call_hook", "llm_response_hook")
"""The hooks a run takes from its SEA, the root layer's first two and then its other three."""
PIN = {"only": ["Amazon Bedrock"], "allow_fallbacks": False}
"""An upstream-provider restriction, as a task on OpenRouter states it in every request body."""
STANDING = "Answer in British English."
"""An instruction of the user's or the caller's own, next to which a summary rule may stand."""


class Events(Printer):
    """Records every event of a run."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def print(self, content: Any, type: str = "text", **kwargs: Any) -> None:
        self.events.append({"type": type, "content": content, **kwargs})

    def token_callback(self, token: str) -> None:
        del token

    def of(self, kind: str) -> list[dict[str, Any]]:
        """Return the recorded events of type *kind*."""
        return [event for event in self.events if event["type"] == kind]


class Sessions:
    """A run's ``llm_call_hook``, remembering the executor of each session of the run."""

    def __init__(self, agent: SorcarAgent, hook: Any) -> None:
        self.agent = agent
        self.hook = hook
        self.executors: list[Any] = []

    def __call__(self, new_messages: list[Any]) -> list[Any]:
        if self.agent._current_executor not in self.executors:
            self.executors.append(self.agent._current_executor)
        return list(self.hook(new_messages))


def _text_stream(text: str) -> bytes:
    """The server-sent events of an Anthropic reply that says *text* (900 tokens in, 60 out)."""
    message: dict[str, Any] = {
        "id": "msg_small", "type": "message", "role": "assistant", "model": SMALL_MODEL,
        "content": [], "stop_reason": None, "usage": {"input_tokens": 900, "output_tokens": 1},
    }
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"message": message}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 60}}),
        ("message_stop", {}),
    ]
    return b"".join(anthropic_server._sse(name, {"type": name, **data}) for name, data in events)


class WriterAnsweringHandler(anthropic_server.ScriptedHandler):
    """The Anthropic stand-in, answering a streamed request without tools from a list of its own.

    Such a request is the summary writer's.  Its reply is a text, an
    HTTP status to fail with, or ``None``: the model opens its answer,
    ``arrived`` is set, and it says nothing until ``released`` is.
    """

    url = ""
    writer_replies: list[str | int | None] = []
    writer_requests: list[dict[str, Any]] = []
    arrivals: list[float] = []
    """When each request arrived (``time.monotonic()``), the writer's among the task's."""
    senders: list[str | None] = []
    """The Authorization header of each request, the writer's among the task's."""
    arrived = threading.Event()
    released = threading.Event()

    def do_POST(self) -> None:  # noqa: N802
        self.arrivals.append(time.monotonic())
        self.senders.append(self.headers.get("authorization"))
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        body = json.loads(raw)
        if body.get("tools") or not body.get("stream"):
            # The scripted handler reads the request itself.
            self.rfile = io.BytesIO(raw)
            super().do_POST()
            return
        self.writer_requests.append(body)
        reply = self.writer_replies[0]
        if reply is None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.flush()
            self.arrived.set()
            self.released.wait(30)
            return
        self.writer_replies.pop(0)
        if isinstance(reply, int):
            self._reply(reply, "application/json", anthropic_server._error_body("scripted failure"))
        else:
            self._reply(200, "text/event-stream", _text_stream(reply))


@contextmanager
def serving(handler: Any) -> Iterator[str]:
    """Serve *handler* on a local port for the block's duration; yield the server's URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def anthropic(
    monkeypatch: pytest.MonkeyPatch, script: list[dict[str, Any]],
    writer_replies: list[str | int | None],
) -> Iterator[type[WriterAnsweringHandler]]:
    """Be Anthropic: serve *script* to the task's model, *writer_replies* to the summary writer.

    Yields the handler class, which holds what the server received.
    """
    handler: Any = type("Handler", (WriterAnsweringHandler,), {
        "script": script, "requests": [], "lock": threading.Lock(),
        "writer_replies": list(writer_replies), "writer_requests": [], "arrivals": [],
        "senders": [], "arrived": threading.Event(), "released": threading.Event(),
    })
    with serving(handler) as handler.url:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", handler.url)
        try:
            yield handler
        finally:
            handler.released.set()


class TenantGateway(chat_server.ScriptedHandler):
    """A gateway that serves one tenant: a request without its key and its header gets a 401."""

    def do_POST(self) -> None:  # noqa: N802
        sender = (self.headers.get("authorization"), self.headers.get("x-tenant"))
        if sender != ("Bearer gateway-key", "tenant-7"):
            self.send_error(401)
            return
        super().do_POST()


@contextmanager
def registered(name: str, script: list[bytes], **flags: Any) -> Iterator[list[dict[str, Any]]]:
    """Register model *name* at a local gateway that answers with *script*; yield its requests.

    The entry holds the gateway's key and header (:class:`TenantGateway`);
    *flags* are what else the user of such an endpoint writes into it (``MY_MODELS.json``).
    """
    with chat_server.serve(script, handler_base=TenantGateway) as (url, requests):
        saved = save_custom_model(
            name, endpoint=url, api_key="gateway-key", headers="x-tenant: tenant-7"
        )
        assert saved is None
        try:
            registry = json.loads(model_info.USER_MY_MODELS_PATH.read_text())
            registry[name].update(flags)
            model_info.USER_MY_MODELS_PATH.write_text(json.dumps(registry))
            yield requests
        finally:
            assert delete_custom_model(name) is None


def bash_step(n: int, prompt_tokens: int = 20_000) -> dict[str, Any]:
    """A scripted turn of the task's model: the ``Bash`` call ``echo <n>``."""
    arguments = {"command": f"echo {n}", "description": f"step {n}"}
    return anthropic_server.tool_use_message("Bash", arguments, prompt_tokens, f"toolu_{n}")


def echo_steps(first: int, last: int) -> list[dict[str, Any]]:
    """Scripted turns ``echo <first>`` to ``echo <last>``, one ``Bash`` call each."""
    return [bash_step(n) for n in range(first, last + 1)]


def finish_step(**arguments: Any) -> dict[str, Any]:
    """The scripted turn that ends the task (or, with ``is_continue=True``, the session)."""
    arguments = {"success": True, "summary_in_html": "<p>done</p>"} | arguments
    return anthropic_server.tool_use_message("finish", arguments, 20_000, "toolu_finish")


def switch_step(model_name: str) -> dict[str, Any]:
    """The scripted turn that moves the task to *model_name* with ``set_model``."""
    return anthropic_server.tool_use_message(
        "set_model", {"model_name": model_name}, 20_000, f"toolu_to_{model_name}"
    )


def run_task(
    work_dir: Path, sea: BaseSea | None = None, agent: SorcarAgent | None = None, **options: Any
) -> tuple[dict[str, Any], list[Any]]:
    """Run *agent* (a new one by default) on :data:`TASK` with the hooks of *sea* (the root layer).

    *options* are laid over the run's settings; a hook set to ``None`` is not installed.

    Returns:
        The run's result and the executor of each of its sessions (none
        for a run without an ``llm_call_hook``).
    """
    agent = agent or SorcarAgent("small-model-summaries")
    run = evaluate_sea([sea or BaseSea()], TASK)
    sessions = Sessions(agent, run.llm_call_hook)
    settings: dict[str, Any] = {
        "model_name": TASK_MODEL, "max_steps": 40, "max_budget": 5.0, "web_tools": False,
        "use_memory": False, "verbose": False,
        "system_prompt_hook": run.system_prompt_hook, "tools_hook": run.tools_hook,
        "llm_call_hook": sessions, "tool_call_hook": run.tool_call_hook,
        "llm_response_hook": run.llm_response_hook,
    } | options
    # No classification call: every model call of the run is one a test scripted.
    agent.classify_task_for_run(settings["model_name"], TASK, enabled=False)
    result = agent.run(prompt_template=TASK, work_dir=str(work_dir), **settings)
    return yaml.safe_load(result), sessions.executors


def unmarked(value: Any) -> Any:
    """Return *value* without the cache breakpoints, which move to the newest block each call."""
    if isinstance(value, dict):
        return {k: unmarked(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [unmarked(item) for item in value]
    return value


def tool_names(request: dict[str, Any]) -> list[str]:
    """Return the names of the tools an Anthropic *request* offers."""
    return [tool["name"] for tool in request["tools"]]


def system_of(request: dict[str, Any]) -> str:
    """Return the system prompt of an Anthropic *request*."""
    return "".join(block["text"] for block in request["system"])


def texts_of(request: dict[str, Any]) -> list[str]:
    """Return what the model reads in the messages of an Anthropic *request*, block by block."""
    texts: list[str] = []
    for message in request["messages"]:
        content = message["content"]
        for block in [{"text": content}] if isinstance(content, str) else content:
            text = block.get("text") or block.get("content") or ""
            # A tool result is a text or a list of text blocks.
            texts.append(text if isinstance(text, str) else "".join(b["text"] for b in text))
    return texts


def notes_of(executor: Any) -> list[str]:
    """Return the harness-written summaries recorded in *executor*'s trajectory."""
    return [
        m["content"] for m in executor.messages
        if m["role"] == "user" and str(m["content"]).startswith(SUMMARY_NOTE_HEAD)
    ]


def summaries_shown(printer: Events) -> list[str]:
    """Return the text of every ``summary`` panel *printer* was sent."""
    return [
        e["tool_input"]["description"] for e in printer.of("tool_call") if e["content"] == "summary"
    ]


@pytest.fixture(autouse=True)
def own_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Give each test a ``MY_MODELS.json`` of its own: its edits, and the gateway task's
    ``rm`` of the file, never reach the registry the session's other tests share."""
    path = tmp_path_factory.mktemp("models") / "MY_MODELS.json"
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", path)


@pytest.fixture
def lever(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ``summary`` lever on, for an account that has an Anthropic key."""
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_small_model_summaries", True)
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")


def test_the_small_model_writes_the_summary_and_the_task_model_reads_it_as_one_appended_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """After the 10th step one request reaches the small model; its text follows the results."""
    printer = Events()
    agent = SorcarAgent("small-model-summaries")
    with anthropic(monkeypatch, [*echo_steps(1, 12), finish_step()], [SUMMARY]) as server:
        result, (executor,) = run_task(tmp_path, agent=agent, printer=printer)
    assert result["success"] is True
    requests = server.requests
    assert all("summary" not in tool_names(request) for request in requests)
    assert "Periodic Activity Summaries" not in system_of(requests[0]), "no tool: no rule for it"

    # One tool-less request to the small model, with the record of steps 1 to 10 alone.
    (written,) = server.writer_requests
    assert written["model"] == SMALL_MODEL and "tools" not in written
    assert written["max_tokens"] == step_summaries.SUMMARY_MAX_TOKENS
    assert written["output_config"] == {"effort": "low"}
    assert "cache_control" not in json.dumps(written), "read once: nothing is written to the cache"
    (prompt,) = [m["content"] for m in written["messages"]]
    assert TASK in prompt and "Step 11" not in prompt
    for n in range(1, 11):
        assert f"Step {n}:\n- Bash(command=echo {n}, description=step {n}) -> {n}" in prompt

    # The 11th request: what the 10th sent, the 10th reply, its result and then the note.
    before, after, later = (request["messages"] for request in requests[9:12])
    assert unmarked(after[: len(before)]) == unmarked(before), "append-only: the cache is read"
    assert len(after) == len(before) + 2
    result_block, note_block = after[-1]["content"]
    assert after[-1]["role"] == "user" and result_block["type"] == "tool_result"
    assert result_block["tool_use_id"] == "toolu_10"
    assert unmarked(note_block) == {"type": "text", "text": NOTE}
    assert unmarked(later[: len(after)]) == unmarked(after), "the note stays where it was sent"
    # Stored once: one message of the trajectory, one block of every later request.
    assert notes_of(executor) == [NOTE]
    assert all(texts_of(request).count(NOTE) == 1 for request in requests[10:])
    # Nobody owes a summary: no reminder of the root layer in what the model reads.
    assert not [text for text in texts_of(requests[-1]) if "summary is due" in text]

    # The events a client renders: the small model's call, then the ``summary`` panel.
    kinds = [(e["type"], e["content"]) for e in printer.events if e["type"] in (
        "tool_call", "tool_result", "llm_call",
    )]
    at = kinds.index(("tool_call", "summary"))
    assert [kind for kind, _ in kinds[at - 2 : at + 3]] == [
        "tool_result", "llm_call", "tool_call", "tool_result", "llm_call",
    ]
    shown = printer.of("tool_result")[10]
    assert (shown["tool_name"], shown["is_error"], shown["content"]) == ("summary", False, "")
    assert summaries_shown(printer) == [SUMMARY]
    (small_call,) = [e for e in printer.of("llm_call") if e["model"] == SMALL_MODEL]
    assert (small_call["input_tokens"], small_call["output_tokens"]) == (900, 60)
    assert small_call["cost"] == pytest.approx(SMALL_CALL_COST) and small_call["step"] == 11
    # Its cost is in the task's budget exactly once.
    calls = printer.of("llm_call")
    assert len(calls) == 14
    assert agent.budget_used == pytest.approx(sum(c["cost"] for c in calls), rel=1e-9)
    assert agent.total_tokens_used == sum(c["input_tokens"] + c["output_tokens"] for c in calls)


@pytest.mark.parametrize(("first_reply", "billed_calls"), [
    pytest.param(400, 1, id="the-request-is-refused"),
    pytest.param(" ", 2, id="the-answer-is-blank"),
])
def test_a_failed_summary_is_skipped_and_the_next_one_covers_its_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None, first_reply: Any,
    billed_calls: int,
) -> None:
    """No summary comes of the first request: the task goes on and step 20 covers 1 to 20."""
    printer = Events()
    agent = SorcarAgent("small-model-summaries")
    script = [*echo_steps(1, 21), finish_step()]
    with anthropic(monkeypatch, script, [first_reply, SUMMARY]) as server:
        result, (executor,) = run_task(tmp_path, agent=agent, printer=printer)
    assert result["success"] is True
    failed, written = (request["messages"][0]["content"] for request in server.writer_requests)
    assert "Step 10:" in failed and "Step 11:" not in failed
    assert "Step 1:" in written and "Step 20:" in written and "Step 21:" not in written
    (result_block,) = server.requests[10]["messages"][-1]["content"]
    assert result_block["tool_use_id"] == "toolu_10", "no note after the failed summary"
    assert texts_of(server.requests[20])[-1] == NOTE
    assert notes_of(executor) == [NOTE] and summaries_shown(printer) == [SUMMARY]
    # A call the provider answered is billed and recorded, whatever it said.
    calls = printer.of("llm_call")
    assert len([call for call in calls if call["model"] == SMALL_MODEL]) == billed_calls
    assert agent.budget_used == pytest.approx(sum(call["cost"] for call in calls), rel=1e-9)


def test_the_sdk_sends_a_request_the_provider_failed_again_and_a_retried_step_asks_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """The writer's request is answered with an HTTP 500 and sent again: one summary.

    The call of the task's model that follows fails too: the step is
    retried, and its summary is not written a second time.
    """
    script = [*echo_steps(1, 10), {"error": "scripted failure"}, finish_step()]
    with anthropic(monkeypatch, script, [500, SUMMARY]) as server:
        result, (executor,) = run_task(tmp_path)
    assert result["success"] is True and len(server.requests) == 12
    first, second = server.writer_requests
    assert first == second and notes_of(executor) == [NOTE]
    assert texts_of(server.requests[10])[-1] == NOTE
    assert texts_of(server.requests[11]).count(NOTE) == 1


def test_a_silent_small_model_costs_the_task_one_timeout_and_is_not_asked_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """The small model opens its answer and says nothing: the summary is given up, once."""
    monkeypatch.setattr(step_summaries, "SUMMARY_TIMEOUT_SECONDS", 2.0)
    with anthropic(monkeypatch, [*echo_steps(1, 11), finish_step()], [None]) as server:
        result, (executor,) = run_task(tmp_path)
    assert result["success"] is True and len(server.requests) == 12
    assert len(server.writer_requests) == 1 and notes_of(executor) == []
    # From the writer's request to the task's next one: at least the timeout.  The single
    # writer request above is what shows no second one; the upper bound is a fail-safe only
    # (the task's own step and a loaded scheduler also count here).
    waited = server.arrivals[11] - server.arrivals[10]
    assert 2.0 <= waited < 30.0, waited


def test_a_stop_during_the_small_models_call_stops_the_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """The user stops the task while the summary is being written: the run ends, as stopped."""
    with anthropic(monkeypatch, [*echo_steps(1, 11), finish_step()], [None]) as server:
        # The Stop is the event the server sets once it has the writer's request.
        stop_signal.set_thread_stop_event(server.arrived)
        try:
            with pytest.raises(KeyboardInterrupt):
                run_task(tmp_path)
        finally:
            stop_signal.set_thread_stop_event(None)
    assert len(server.writer_requests) == 1
    assert len(server.requests) == 10, "no call of the task's model after the Stop"


@pytest.mark.parametrize("stopped", [False, True], ids=["the-run-ends", "the-run-is-stopped"])
def test_the_session_a_summary_was_asked_for_does_not_live_on_with_the_idle_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None, stopped: bool
) -> None:
    """The agent outlives its run; the run's hooks, and the session they remember, do not."""
    agent = SorcarAgent("small-model-summaries")
    sessions = Sessions(agent, evaluate_sea([BaseSea()], TASK).llm_call_hook)
    script = [*echo_steps(1, 11), finish_step()]
    with anthropic(monkeypatch, script, [None if stopped else SUMMARY]) as server:
        if stopped:
            stop_signal.set_thread_stop_event(server.arrived)
        try:
            with pytest.raises(KeyboardInterrupt) if stopped else nullcontext():
                run_task(tmp_path, agent=agent, llm_call_hook=sessions)
        finally:
            stop_signal.set_thread_stop_event(None)
    session = weakref.ref(sessions.executors.pop())
    gc.collect()
    assert session() is None


def test_a_summary_that_uses_up_the_budget_ends_the_task_before_its_next_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """Ten steps leave less than the summary costs: the task's model is not asked an 11th time."""
    price_in, price_out = get_model_prices(TASK_MODEL)
    ten_steps = 10 * (20_000 * price_in + 30 * price_out) / 1e6
    cap = ten_steps + SMALL_CALL_COST / 2
    printer = Events()
    agent = SorcarAgent("small-model-summaries")
    with anthropic(monkeypatch, [*echo_steps(1, 11), finish_step()], [SUMMARY]) as server:
        with pytest.raises(BudgetExceededError):
            run_task(tmp_path, agent=agent, printer=printer, max_budget=cap)
    assert len(server.requests) == 10 and len(server.writer_requests) == 1
    assert summaries_shown(printer) == [SUMMARY], "written and paid for: shown"
    assert agent.budget_used == pytest.approx(ten_steps + SMALL_CALL_COST)


def with_summary_tool(tools: list[Any]) -> list[Any]:
    """A ``tools_hook`` of the caller's own, which is no root layer's, that adds ``summary``."""
    return [*tools, summary]


@pytest.mark.parametrize("options", [
    pytest.param(dict.fromkeys(HOOKS), id="a-run-without-hooks"),
    pytest.param(dict.fromkeys(HOOKS[2:]), id="the-root-layers-tools-hook-alone"),
    pytest.param({"tools": [summary]}, id="the-tool-passed-by-the-caller"),
    pytest.param({"tools_hook": with_summary_tool}, id="the-tool-added-by-the-callers-hook"),
])
def test_the_model_is_offered_no_summary_tool_whoever_added_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None, options: dict[str, Any]
) -> None:
    """The harness writes the summary; no request offers the tool and nobody asks for a call."""
    printer = Events()
    with anthropic(monkeypatch, [*echo_steps(1, 11), finish_step()], [SUMMARY]) as server:
        result, _ = run_task(tmp_path, tool_profile="shell+control", printer=printer, **options)
    assert result["success"] is True
    assert len(server.writer_requests) == 1 and summaries_shown(printer) == [SUMMARY]
    assert texts_of(server.requests[10])[-1] == NOTE
    # The restricted-profile note lists the tools every request offers.
    system = system_of(server.requests[0])
    listed = system.split("plus finish: ", 1)[1].split(". Rules above", 1)[0]
    noted = {name.strip() for name in listed.replace("\n", " ").split(",")}
    assert noted == {"Bash", "bash_job", "Read", "run_commands_parallel", "set_model"}
    assert all(set(tool_names(request)) == noted | {"finish"} for request in server.requests)
    assert "`summary`" not in system
    assert not [text for text in texts_of(server.requests[-1]) if "summary is due" in text]


@pytest.mark.parametrize(("sea", "options", "kept"), [
    pytest.param(MergeSea, {}, "Finish with a short summary of each file", id="the-sea"),
    pytest.param(
        BaseSea, {"model_config": {"system_instruction": f"{STANDING}\n{SUMMARY_RULES}"}},
        STANDING, id="the-callers-own-system-prompt",
    ),
    pytest.param(BaseSea, {}, STANDING, id="the-users-standing-instructions"),
])
def test_the_prompt_sent_asks_for_no_summary_call_wherever_the_rule_came_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None, sea: type[BaseSea],
    options: dict[str, Any], kept: str,
) -> None:
    """The user's ``AGENTS.md`` states the rule, and so does what the case names: none is sent."""
    standing_instructions = agents_md_path()
    standing_instructions.parent.mkdir(parents=True, exist_ok=True)
    standing_instructions.write_text(f"{STANDING}\n{SUMMARY_RULES}", encoding="utf-8")
    try:
        with anthropic(monkeypatch, [*echo_steps(1, 11), finish_step()], [SUMMARY]) as server:
            result, _ = run_task(tmp_path, sea(), tool_profile="shell+control", **options)
    finally:
        standing_instructions.unlink()
    assert result["success"] is True and len(server.writer_requests) == 1
    system = system_of(server.requests[0])
    assert kept in system, "what else the source says stays"
    assert "`summary`" not in system and "Periodic Activity Summaries" not in system
    assert all("summary" not in tool_names(request) for request in server.requests)


def test_a_sub_agent_gets_a_writer_of_its_own_and_the_daemons_printer_shows_its_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """A dispatched sub-task's summaries are written for it too, as every client renders them."""
    agent = SorcarAgent("small-model-summaries-sub-agent")
    # What the daemon's task runner stamps on the agent of a dispatched sub-task.
    agent._subagent_info = {
        "parent_task_id": "parent", "parent_tab_id": "", "reviewer": False, "side_channel": False,
    }
    # The daemon's printer: what it broadcasts is what every client renders.
    printer = JsonPrinter()
    printer._thread_local.task_id = "sub-task"
    printer.start_recording()
    with anthropic(monkeypatch, [*echo_steps(1, 11), finish_step()], [SUMMARY]):
        result, (executor,) = run_task(tmp_path, agent=agent, printer=printer)
    events = printer.stop_recording()
    assert result["success"] is True
    (panel,) = [e for e in events if e["type"] == "tool_call" and e["name"] == "summary"]
    closing = events[events.index(panel) + 1]
    assert panel["description"] == SUMMARY and closing["type"] == "tool_result"
    (small_call,) = [e for e in events if e["type"] == "llm_call" and e["model"] == SMALL_MODEL]
    assert small_call["cost"] == pytest.approx(SMALL_CALL_COST)
    assert small_call["taskId"] == "sub-task" and notes_of(executor) == [NOTE]


class AccountChange:
    """An ``llm_call_hook`` at whose *at*-th call the settings name another Anthropic account.

    As a save in the settings panel does while a task runs: another
    endpoint and key for every model built from then on.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, at: int, url: str) -> None:
        self.monkeypatch = monkeypatch
        self.calls_left = at
        self.url = url

    def __call__(self, new_messages: list[Any]) -> list[Any]:
        self.calls_left -= 1
        if not self.calls_left:
            self.monkeypatch.setenv("ANTHROPIC_BASE_URL", self.url)
            self.monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "another-key")
        return new_messages


def test_the_summary_is_requested_through_the_client_of_the_tasks_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """Before the 11th call the settings name another Anthropic endpoint and key.

    The task's model goes on with the client it has, and the summary's
    request leaves through that client: the other endpoint receives
    nothing, and every request carries the key the task started with.
    """
    script = [*echo_steps(1, 11), finish_step()]
    with anthropic(monkeypatch, [], [SUMMARY]) as other:
        with anthropic(monkeypatch, script, [SUMMARY]) as server:
            result, _ = run_task(tmp_path, llm_call_hook=AccountChange(monkeypatch, 11, other.url))
    assert result["success"] is True
    assert other.senders == [] and len(server.writer_requests) == 1
    assert server.senders == ["Bearer local"] * 13


def test_set_model_leaves_the_writing_to_the_harness_on_the_route_the_task_is_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """A task switched to the small model itself, then to a model registered at a gateway.

    The toolset of a run is fixed when it starts, so neither model gets
    a ``summary`` tool and the harness goes on writing: with the small
    model of the provider the task is on, at the gateway with the task's
    own model.  The registered name is a Claude model's, and the first
    step at the gateway removes the registration: the provider the name
    routes to on its own is still sent none of the steps made there, and
    the summary's request names the model as the task's do, not as the
    name reads without its registration (a Claude model at an effort).
    The gateway serves the key and the header of that registration alone,
    and the task restricts the upstream provider in every request body:
    the summary's request is sent as the task's are, with a reasoning
    setting of its own.  The gateway's requests also show the note in a
    chat completion.
    """
    routing = {"extra_body": {"provider": PIN, "reasoning": {"effort": "high"}}}
    at_gateway = "claude-opus-4-6-xhigh"
    forget = f"rm -- {shlex.quote(model_info.USER_MY_MODELS_PATH.as_posix())}"
    chat_script = [
        chat_server.tool_call_body("Bash", {"command": forget, "description": "step 14"}, 500),
        *(chat_server.tool_call_body("Bash", {"command": f"echo {n}", "description": "echo"}, 500)
          for n in range(15, 21)),
        chat_server.text_body("- Steps 11 to 20 echoed their numbers."),
        chat_server.finish_body("<p>done</p>"),
    ]
    script = [
        *echo_steps(1, 2), switch_step(SMALL_MODEL), *echo_steps(4, 12), switch_step(at_gateway),
    ]
    with anthropic(monkeypatch, script, [SUMMARY]) as server:
        with registered(at_gateway, chat_script) as chat:
            result, (executor,) = run_task(tmp_path, model_config=routing)
            assert model_info.custom_model_config(at_gateway) is None, "forgotten during the run"
    assert result["success"] is True
    assert [r["model"] for r in server.requests] == [TASK_MODEL] * 3 + [SMALL_MODEL] * 10
    assert all("summary" not in tool_names(r) for r in server.requests)
    (written,) = server.writer_requests
    assert written["model"] == SMALL_MODEL and texts_of(server.requests[10])[-1] == NOTE
    # At the gateway: steps 14 to 20, the summary by the model itself, then the finish.
    writer_request, next_request = chat[7], chat[8]
    assert "tools" not in writer_request and writer_request["model"] == at_gateway
    assert all(r["provider"] == PIN for r in (*server.requests, written, *chat))
    assert next_request["reasoning"] == {"effort": "high"}
    assert "reasoning" not in written and "reasoning" not in writer_request
    prompt = writer_request["messages"][-1]["content"]
    assert "Step 11:" in prompt and "Step 10:" not in prompt
    assert all(
        "summary" not in [t["function"]["name"] for t in r["tools"]] for r in chat if "tools" in r
    )
    tool_message, note_message = next_request["messages"][-2:]
    assert tool_message["role"] == "tool"
    assert note_message == {
        "role": "user", "content": SUMMARY_NOTE_HEAD + "- Steps 11 to 20 echoed their numbers.",
    }
    assert len(notes_of(executor)) == 2


def test_a_session_that_ends_on_its_tenth_reply_is_summarized_and_leaves_the_next_no_debt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """Nine steps and a ``finish`` that hands over: the summary is written as the session ends.

    It is shown before the session's result and recorded, and no model
    reads it; the next session summarizes its own steps alone.
    """
    printer = Events()
    go_on = finish_step(success=False, is_continue=True, summary_in_html="<p>echoed 1 to 9</p>")
    script = [*echo_steps(1, 9), go_on, *echo_steps(10, 20), finish_step()]
    later = "- Ran `echo 10` to `echo 19`."
    with anthropic(monkeypatch, script, [SUMMARY, later]) as server:
        result, (first, second) = run_task(tmp_path, printer=printer)
    assert result["success"] is True
    assert notes_of(first) == [NOTE] and notes_of(second) == [SUMMARY_NOTE_HEAD + later]
    assert not [request for request in server.requests if NOTE in texts_of(request)]
    called = [event["content"] for event in printer.of("tool_call")]
    assert called[:11] == ["Bash"] * 9 + ["summary", "finish"]
    assert summaries_shown(printer) == [SUMMARY, later]
    ended, written = (request["messages"][0]["content"] for request in server.writer_requests)
    assert "Step 9:\n- Bash(command=echo 9," in ended and "Step 10:" not in ended
    assert "Step 1:\n- Bash(command=echo 10," in written
    assert "Step 10:\n- Bash(command=echo 19," in written
    assert "command=echo 9," not in written, "the first session's steps are not this session's"


class EndOfRun:
    """An ``llm_response_hook`` of the caller's that ends the run on its *at*-th reply."""

    def __init__(self, at: int) -> None:
        self.replies_left = at

    def __call__(self, reply: LLMReply) -> Verdict:
        self.replies_left -= 1
        return ALLOW if self.replies_left else end_run("<p>enough</p>")


def test_a_run_the_callers_hook_ends_on_its_tenth_reply_is_summarized_as_well(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """The tenth reply asks for a tenth step and the caller's hook ends the run instead."""
    printer = Events()
    with anthropic(monkeypatch, echo_steps(1, 10), [SUMMARY]) as server:
        result, _ = run_task(tmp_path, printer=printer, llm_response_hook=EndOfRun(10))
    assert result["success"] is True and "enough" in result["summary"]
    assert len(server.requests) == 10 and summaries_shown(printer) == [SUMMARY]
    (written,) = server.writer_requests
    assert "Step 9:" in written["messages"][0]["content"]


class BedrockRuntime(BaseHTTPRequestHandler):
    """Be Bedrock's runtime for a Claude model: answer with text, record whose key signed what."""

    signed: list[tuple[str, str]]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Write no access log."""

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        access_key = self.headers["authorization"].split("Credential=")[1].split("/")[0]
        self.signed.append(("task" if body.get("tools") else "digest", access_key))
        data = anthropic_server._bedrock_stream(_text_stream("Nothing is left to do."))
        self.send_response(200)
        self.send_header("Content-Type", "application/vnd.amazon.eventstream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def aws_login(keys: Path, who: str) -> None:
    """Have the AWS profile's ``credential_process`` hand out *who*'s keys from now on.

    They expire in eight minutes: botocore asks the process again before every request.
    """
    expiry = datetime.now(UTC) + timedelta(minutes=8)
    keys.write_text(json.dumps({
        "Version": 1, "AccessKeyId": f"KEY-{who}", "SecretAccessKey": f"secret-{who}",
        "SessionToken": f"token-{who}", "Expiration": expiry.isoformat(),
    }))


class EndAsAnotherLogin:
    """A caller's ``llm_response_hook``: with reply ten AWS hands out other keys, the run ends."""

    def __init__(self, keys: Path) -> None:
        self.keys = keys

    def __call__(self, reply: LLMReply) -> Verdict:
        if reply.step != step_summaries.SUMMARY_EVERY_STEPS:
            return ALLOW
        aws_login(self.keys, "B")
        return end_run("<p>enough</p>")


def test_a_session_that_ends_on_bedrock_gets_no_summary_signed_as_another_login(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """A Bedrock client signs each request with the keys AWS hands out then: none follows the last.

    The task moves to Claude on Bedrock with its ninth reply, under a profile
    whose keys are short-lived, and the login changes when the tenth reply
    ends the run.  A summary written then would be the only request signed
    with the new keys, sent as an account no call of the task used.
    """
    keys, config, unused = tmp_path / "keys.json", tmp_path / "aws-config", tmp_path / "unused"
    aws_login(keys, "A")
    unused.touch()
    # The keys are printed by this interpreter (Windows has no ``/bin/cat``), on a command
    # line quoted the way botocore splits one on each system.
    printer = [sys.executable, "-m", "json.tool", str(keys)]
    quote = subprocess.list2cmdline if IS_WINDOWS else shlex.join
    config.write_text(
        f"[profile rotating]\nregion = us-west-2\ncredential_process = {quote(printer)}\n"
    )
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                 "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(DEFAULT_CONFIG, name, "")
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_PROFILE", "rotating")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(unused))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    bedrock: Any = type("Bedrock", (BedrockRuntime,), {"signed": []})
    script = [*echo_steps(1, 8), switch_step("bedrock/global.anthropic.claude-sonnet-5-5")]
    with serving(bedrock) as url, anthropic(monkeypatch, script, []) as first:
        monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", url)
        result, _ = run_task(tmp_path, llm_response_hook=EndAsAnotherLogin(keys))
    assert result["success"] is True and "enough" in result["summary"]
    assert len(first.requests) == 9 and first.writer_requests == []
    assert bedrock.signed == [("task", "KEY-A")]


def test_a_hand_off_gives_the_harness_written_summary_to_the_summarizer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """The session runs out of context after its summary: the hand-off digest lists it."""
    # The reply of the hand-off summarizer, which the session's full context calls for.
    handed = anthropic_server.tool_use_message(
        "finish", {"result": "<p>echoed 1 to 11</p>"}, 20_000, "toolu_hand_off"
    )
    script = [*echo_steps(1, 10), bash_step(11, prompt_tokens=499_000), handed, finish_step()]
    with anthropic(monkeypatch, script, [SUMMARY]) as server:
        result, executors = run_task(tmp_path)
    assert result["success"] is True and len(executors) == 2
    summarizer_request, next_session = server.requests[11:]
    assert tool_names(summarizer_request) == ["finish"]
    listed = f"## Progress summaries the session wrote (all 1, oldest first)\n{SUMMARY}\n"
    assert [text for text in texts_of(summarizer_request) if listed in text]
    assert [text for text in texts_of(next_session) if "echoed 1 to 11" in text]
    assert len(server.writer_requests) == 1


def responses_call(arguments: dict[str, Any], input_tokens: int = 500) -> bytes:
    """A scripted Responses-API reply: one ``Bash`` call, at a context of *input_tokens*."""
    call = chat_server.responses_call_item("Bash", arguments)
    return chat_server.responses_body([call], input_tokens)


def test_the_responses_api_reads_the_note_after_the_outputs_and_keeps_it_when_they_are_compacted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """The note is a message item behind the ``function_call_output``, and no tool output.

    The task moves in its first step to a model registered at an endpoint
    that serves ``/responses``.  The agent replaces that model's old tool
    outputs by stubs itself: the summary behind them stays.
    """
    # Below the context at which a session of this model (128k tokens) is handed off.
    monkeypatch.setattr(DEFAULT_CONFIG, "compaction_start_tokens", 30_000)
    custom = "summary-lever-responses-model"
    big = {"command": "seq 1 9000", "description": "count", "max_output_chars": 50_000}
    responses_script = [
        *(responses_call(big) for _ in range(2, 11)),
        chat_server.responses_body([chat_server.responses_text_item(SUMMARY)]),
        # The context the model reports is at the threshold: the next call is compacted.
        responses_call({"command": "echo 11", "description": "echo"}, 30_000),
        chat_server.responses_body([chat_server.responses_call_item(
            "finish", {"success": True, "summary_in_html": "<p>done</p>"}
        )]),
    ]
    with anthropic(monkeypatch, [switch_step(custom)], []):
        with registered(custom, responses_script, use_responses_api=True) as received:
            result, (executor,) = run_task(tmp_path)
    assert result["success"] is True
    earlier, written, after_note, compacted = (request["input"] for request in received[8:])
    assert "tools" not in received[9] and "Step 10:" in json.dumps(written)
    assert all("summary" not in [t["name"] for t in r["tools"]] for r in received if "tools" in r)
    output_item, note_item = after_note[-2:]
    assert output_item["type"] == "function_call_output"
    assert note_item == {"role": "user", "content": NOTE}
    assert after_note[: len(earlier)] == earlier, "append-only"
    assert after_note.count(note_item) == 1 == compacted.count(note_item)
    # The first output is the short result of ``set_model``; the second the oldest ``seq``.
    outputs = [str(item["output"]) for item in compacted if item.get("type") == output_item["type"]]
    assert outputs[1].startswith(STUB_PREFIX), [output[:40] for output in outputs]
    assert STUB_PREFIX not in json.dumps(after_note) and notes_of(executor) == [NOTE]


class GovCloudFromReplyTen:
    """A caller's ``llm_response_hook``: with reply ten the settings name AWS GovCloud.

    As a save in the settings panel does while a task runs.  *url* is the
    runtime endpoint of that region; a local one is named by the
    environment variable the adapter reads with the region.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, url: str) -> None:
        self.monkeypatch = monkeypatch
        self.url = url

    def __call__(self, reply: LLMReply) -> Verdict:
        if reply.step == step_summaries.SUMMARY_EVERY_STEPS:
            self.monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", "us-gov-west-1")
            self.monkeypatch.setenv("AWS_BEDROCK_BASE_URL", self.url)
        return ALLOW


class InOrder:
    """A runtime endpoint's responder: each request gets the next of *bodies*; the last repeats."""

    def __init__(self, bodies: list[bytes]) -> None:
        self.bodies = [json.loads(body) for body in bodies]
        self.asked = 0

    def __call__(self, request: Request) -> Reply:
        self.asked += 1
        return Reply(json_body=self.bodies[min(self.asked, len(self.bodies)) - 1])


def test_a_gpt_task_on_bedrock_is_summarized_through_its_client_at_the_price_of_its_region(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """Before the summary the settings name AWS GovCloud, where the task's model costs more.

    The task moves to GPT on Bedrock with its ninth reply.  That adapter
    reads region and credentials again before every request and would
    leave its client for one of the region it reads.  The summary's
    request leaves through the client the task's model holds: on the
    connection of its tenth call, to that call's endpoint.  It is
    billed at that region's price.  The model's own next call follows
    the settings, as ever.
    """
    name = "bedrock/openai.gpt-6-astra"
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_BEARER_TOKEN_BEDROCK", "bedrock-key")
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", "us-west-2")
    price_in, price_out = get_model_prices(name)  # of us-west-2, which the settings name now
    in_us_west = [
        responses_call({"command": "echo 10", "description": "step 10"}),
        chat_server.responses_body([chat_server.responses_text_item(SUMMARY)]),
    ]
    # A call id of its own, as a provider gives every call: the tenth call's is ``call_1``.
    in_govcloud = [chat_server.responses_body([chat_server.responses_call_item(
        "finish", {"success": True, "summary_in_html": "<p>done</p>"}, "call_2"
    )])]
    agent = SorcarAgent("small-model-summaries")
    script = [*echo_steps(1, 8), switch_step(name)]
    with ScriptedOpenAIServer(InOrder(in_us_west)) as us_west:
        with ScriptedOpenAIServer(InOrder(in_govcloud)) as govcloud:
            monkeypatch.setenv("AWS_BEDROCK_BASE_URL", us_west.base_url)
            with anthropic(monkeypatch, script, []) as first:
                change = GovCloudFromReplyTen(monkeypatch, govcloud.base_url)
                result, (executor,) = run_task(tmp_path, agent=agent, llm_response_hook=change)
            sent, gov_sent = us_west.requests, govcloud.requests
    assert result["success"] is True and first.writer_requests == []
    # us-west-2 got the tenth call and then the summary's request, GovCloud the eleventh call.
    assert ["tools" in request.body for request in sent] == [True, False]
    assert ["tools" in request.body for request in gov_sent] == [True]
    assert "Step 10:" in json.dumps(sent[1].body) and notes_of(executor) == [NOTE]
    # One client sent both: the summary's request came on the connection of the tenth call.
    assert sent[0].connection_key == sent[1].connection_key
    # The summary's call is the one the session's executor did not make: 500 tokens in, 100 out.
    summary_cost = agent.budget_used - executor.budget_used
    assert summary_cost == pytest.approx((500 * price_in + 100 * price_out) / 1e6)


class NeverEnding:
    """A gateway's responder: no answer ends until ``whole`` is set; from then on each is whole.

    The headers of such an answer come at once and a byte every 20 ms
    keeps its read alive until the client hangs up, so that only the
    deadline of the request as a whole cuts it.  A read that misses
    its byte on a busy machine makes the SDK ask again, and that
    answer does not end either.
    """

    def __init__(self) -> None:
        self.whole = False

    def __call__(self, request: Request) -> Reply:
        body = json.loads(chat_server.text_body(SUMMARY))
        return Reply(json_body=body, trickle=None if self.whole else threading.Event())


def test_a_task_model_whose_client_an_abort_closed_still_gets_its_summary_and_goes_on() -> None:
    """The adapter closed and dropped its client to abort a request: the writer builds one.

    At the level of the model, because a run cannot stage it reliably:
    a summary is asked for in that state only when the tenth reply
    landed while the deadline's abort of its request ran (the turn
    returns, the client is gone), and after an abort that fails the
    call the retried call builds a client before any summary is due.
    So a request of the model is cut at its deadline here, and the
    writer is bound to the model as ``StepSummaries._ask`` binds it.
    It sends as the task does, and the task's next call leaves through
    the client it built.
    """
    gateway = NeverEnding()
    with ScriptedOpenAIServer(gateway) as server:
        config: dict[str, Any] = {
            "base_url": server.base_url, "api_key": "gateway-key", "timeout": 0.5,
            "extra_headers": {"x-tenant": "tenant-7"},
        }
        live = model_info.model(chat_server.MODEL, config)
        live.initialize(TASK)
        # The deadline of the request (1.5 s) ends it, whether or not a read missed its byte.
        with pytest.raises(TimeoutError, match="exceeded"):
            live.generate()
        assert live.client is None, "the deadline's abort closed the client and dropped it"
        gateway.whole = True
        writer = model_info.bound_like(
            live, live.model_name, step_summaries.writer_config(live.model_config)
        )
        writer.add_message_to_conversation("user", "## Record of the steps")
        text, _ = writer.generate()
        model_info.share_client(writer, live)
        assert text == SUMMARY
        assert live.generate()[0] == SUMMARY, "the task goes on"
        *_, written, next_call = server.requests
    assert written.body["messages"][-1]["content"] == "## Record of the steps"
    sender = (written.headers["authorization"], written.headers["x-tenant"])
    assert sender == ("Bearer gateway-key", "tenant-7")
    assert written.connection_key == next_call.connection_key


class GeminiHandler(BaseHTTPRequestHandler):
    """A Gemini endpoint: each ``streamGenerateContent`` gets the next scripted chunk."""

    script: list[dict[str, Any]] = []
    requests: list[tuple[str, dict[str, Any]]] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        self.requests.append((self.path, body))
        data = f"data: {json.dumps(self.script[len(self.requests) - 1])}\r\n\r\n".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


GEMINI_USAGE = {"promptTokenCount": 900, "candidatesTokenCount": 60, "totalTokenCount": 960}


def gemini_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """A scripted Gemini reply: one call of the tool *name*."""
    return gemini.chunk([gemini.function_call_part(name, arguments)], GEMINI_USAGE, "STOP")


def test_gemini_keeps_its_own_tool_and_after_a_set_model_is_sent_no_note(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None
) -> None:
    """A Gemini model has a cheaper small model and still starts with its own ``summary`` tool.

    A task moved to it mid-run has none: the summary is written, shown
    and recorded, and the request of the task's model is what it is
    without summaries, with no user turn of text behind the function response.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "GEMINI_API_KEY", "local")
    task_model = "gemini-3.1-pro-preview"
    small = model_info.get_fast_model_for(task_model)
    assert small and get_model_prices(small)[1] < get_model_prices(task_model)[1]
    assert small_model_for(task_model) == "" == small_model_for(f"openrouter/google/{task_model}")
    handler: Any = type("Handler", (GeminiHandler,), {"requests": [], "script": [
        *(gemini_call("Bash", {"command": f"echo {n}", "description": f"step {n}"})
          for n in range(2, 11)),
        gemini.chunk([gemini.text_part(SUMMARY)], GEMINI_USAGE, "STOP"),
        gemini_call("finish", {"success": True, "summary_in_html": "<p>done</p>"}),
    ]})
    printer = Events()
    with serving(handler) as url, anthropic(monkeypatch, [switch_step(task_model)], []) as first:
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
        result, (executor,) = run_task(tmp_path, printer=printer)
    assert result["success"] is True
    assert "summary" not in tool_names(first.requests[0]) and first.writer_requests == []
    paths = [path for path, _ in handler.requests]
    assert [task_model in path for path in paths] == [True] * 9 + [False, True]
    assert small.removesuffix("-medium") in paths[9]
    previous, written, last = (body for _, body in handler.requests[8:])
    assert "tools" not in written and "Step 10:" in json.dumps(written["contents"])
    assert summaries_shown(printer) == [SUMMARY] and notes_of(executor) == [NOTE]
    # The request after the summary: the one before it, the model's turn and its function response.
    assert last["contents"][: len(previous["contents"])] == previous["contents"]
    assert len(last["contents"]) == len(previous["contents"]) + 2
    assert "functionResponse" in last["contents"][-1]["parts"][0]
    assert all(last[key] == previous[key] for key in ("systemInstruction", "tools"))


@pytest.mark.parametrize(("options", "summaries", "small_elsewhere", "has_tool"), [
    pytest.param({"model_name": SMALL_MODEL}, True, False, True, id="the-small-model-itself"),
    pytest.param({"tool_profile": "shell"}, True, False, False, id="a-profile-without-the-tool"),
    pytest.param({"append_basic_tools": False}, True, False, False, id="no-built-in-tools"),
    pytest.param({}, False, False, False, id="summaries-switched-off"),
    # The small model's name runs at a gateway that does not serve the task.
    pytest.param({}, True, True, True, id="the-small-model-registered-at-another-endpoint"),
])
def test_a_run_the_lever_does_not_apply_to_is_what_it_was(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lever: None, options: dict[str, Any],
    summaries: bool, small_elsewhere: bool, has_tool: bool,
) -> None:
    """Such a run has the ``summary`` tool it had, or none as before, and nobody writes for it."""
    monkeypatch.setattr(DEFAULT_CONFIG, "summaries", summaries)
    elsewhere: AbstractContextManager[list[dict[str, Any]]] = (
        registered(SMALL_MODEL, []) if small_elsewhere else nullcontext([])
    )
    with anthropic(monkeypatch, [*echo_steps(1, 11), finish_step()], [SUMMARY]) as server:
        with elsewhere as sent:
            result, _ = run_task(tmp_path, **options)
    assert result["success"] is True and server.writer_requests == [] and sent == []
    assert ("summary" in tool_names(server.requests[0])) is has_tool


def test_without_the_lever_the_task_model_has_the_tool_and_is_told_when_a_summary_is_due(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Lever off (the default): the root layer's cadence note, and no call of a small model."""
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
    assert DEFAULT_CONFIG.cache_small_model_summaries is False
    with anthropic(monkeypatch, [*echo_steps(1, 11), finish_step()], []) as server:
        result, _ = run_task(tmp_path)
    assert result["success"] is True and server.writer_requests == []
    assert "summary" in tool_names(server.requests[0])
    assert "Periodic Activity Summaries" in system_of(server.requests[0])
    assert SUMMARY_DUE_NOTE.format(every=10) in texts_of(server.requests[11])[-1]


def test_which_task_models_get_a_small_model_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a model dearer than the small model its own vendor has at its own, configured, route."""
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
    monkeypatch.setattr(DEFAULT_CONFIG, "OPENROUTER_API_KEY", "local")
    assert small_model_for(TASK_MODEL) == "", "the lever is off by default"
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_small_model_summaries", True)
    assert small_model_for(TASK_MODEL) == SMALL_MODEL
    assert small_model_for(TASK_MODEL, {"base_url": "http://127.0.0.1:1"}) == "", "own endpoint"
    # A subscription model, like one nobody priced, has no price to save on.
    assert small_model_for("cc/opus") == "" == small_model_for("codex/gpt-6-astra")
    assert small_model_for("a-model-nobody-priced") == ""
    on_openrouter = small_model_for("openrouter/anthropic/claude-sonnet-5.5")
    assert on_openrouter == "openrouter/anthropic/claude-haiku-5.5-medium"
    # OpenRouter's fast model is a Claude model: a GPT task there is given OpenAI's small model,
    # and a task of a vendor without one keeps its steps with its own.
    on_openrouter = small_model_for("openrouter/openai/gpt-6.3-astra-max")
    assert on_openrouter == "openrouter/openai/gpt-6-luna-medium"
    assert small_model_for("openrouter/openai/gpt-6-luna-medium") == "", "nothing to save"
    # A catalog without that small model leaves the GPT task its own summary tool.
    monkeypatch.delitem(model_info.MODEL_INFO, "openrouter/openai/gpt-6-luna-medium")
    assert small_model_for("openrouter/openai/gpt-6.3-astra-max") == ""
    assert get_model_prices("openrouter/minimax/minimax-m4")[1] > get_model_prices(SMALL_MODEL)[1]
    assert small_model_for("openrouter/minimax/minimax-m4") == ""
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "")
    assert small_model_for(TASK_MODEL) == "", "no key of the provider: no call to its small model"
