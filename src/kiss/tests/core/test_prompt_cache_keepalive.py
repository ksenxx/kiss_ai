# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the prompt-cache keep-alive during long tool calls.

A real :class:`KISSAgent` runs the native Anthropic adapter against the
scripted local Messages server (:mod:`local_anthropic_server`); the tests
check which tool calls get a keep-alive, what each ping sends, that pings
never enter the conversation, and that their cost lands in the budget.
The OpenAI-compatible adapter needs no keep-alive and is checked to send
none.  The last tests end a tool call while the keep-alive asks the
budget, and deliver a task Stop where the keep-alive sets its stop event.
"""

from __future__ import annotations

import _thread
import functools
import sys
import threading
import time
from types import FrameType
from typing import Any

import pytest
from anthropic import Anthropic
from pydantic import BaseModel

import kiss.core.prompt_cache_keepalive as keepalive
from kiss.core import stop_signal, tool_interrupt
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import BudgetExceededError
from kiss.core.models.anthropic_model import (
    KEEP_ALIVE_MAX_TOKENS,
    KEEP_ALIVE_TEXT,
    AnthropicModel,
)
from kiss.core.models.model_info import calculate_cost
from kiss.core.prompt_cache_keepalive import PromptCacheKeepAlive, is_long_running_call
from kiss.core.utils import finish
from kiss.tests.agents.sorcar import local_model_server as openai_server
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.lock_injection import stop_as_it_takes_its_lock


def test_is_long_running_call() -> None:
    assert is_long_running_call("Bash", {"command": "ls", "timeout_seconds": 300})
    assert is_long_running_call("Bash", {"command": "ls", "timeout_seconds": "900"})
    assert is_long_running_call("run_agent", {"agent": "cron", "task": "x", "timeout": "600"})
    assert is_long_running_call("run_parallel", {"tasks": "[]"})
    assert is_long_running_call("run_commands_parallel", {"commands": "[]"})
    assert is_long_running_call("bash_job", {"job_id": "j1", "action": "wait"})
    # Waiting on a person or another agent outlives the cache whatever the timeout.
    assert is_long_running_call("ask_user_question", {"question": "ok?"})
    assert is_long_running_call(
        "agent_job", {"job_id": "a1", "action": "wait", "timeout_seconds": "30"}
    )
    assert not is_long_running_call("agent_job", {"job_id": "a1", "action": "tail"})
    assert not is_long_running_call("bash_job", {"job_id": "j1", "action": "tail"})
    assert not is_long_running_call("bash_job", {"job_id": "j1"})
    assert not is_long_running_call("Bash", {"command": "ls", "timeout_seconds": 120})
    assert not is_long_running_call("Bash", {"command": "ls", "timeout_seconds": "soon"})
    # A JSON integer too large for a float (``float()`` raises OverflowError,
    # not ValueError) is the tool's to reject, not the classifier's to raise on.
    assert not is_long_running_call("Bash", {"command": "ls", "timeout_seconds": 10**400})
    assert not is_long_running_call("Bash", {"command": "ls"})
    assert not is_long_running_call("Read", {"file_path": "/x", "timeout": None})


# How long the tools below wait for what a test needs of the keep-alive.
_DEADLINE_SECONDS = 30.0


def _pings_received(requests: list[dict[str, Any]], count: int) -> None:
    """Return once the scripted server has received *count* pings (30 s at most).

    The keep-alive is left joining a ping in flight, so each of them is billed.
    """
    deadline = time.monotonic() + _DEADLINE_SECONDS
    while sum(not r.get("stream") for r in requests) < count and time.monotonic() < deadline:
        time.sleep(0.01)


def _keepalive_ended() -> None:
    """Return once every keep-alive thread has ended by itself (30 s at most): at its cap,
    a failed ping, a refused budget or a model that needs no keep-alive."""
    for thread in threading.enumerate():
        if thread.name == "prompt-cache-keepalive":
            thread.join(_DEADLINE_SECONDS)


# What ``slow_tool`` and ``failing_tool`` wait for, standing in for a long build:
# one second by default, which is all a test that expects no ping needs; a test
# sets ``_pings_received`` or ``_keepalive_ended`` through
# ``monkeypatch.setitem(globals(), ...)``, so no count rests on the scheduler.
_RELEASE: Any = functools.partial(time.sleep, 1.0)


def slow_tool(timeout_seconds: int) -> str:
    """Wait for ``_RELEASE`` (standing in for a long build) and report it.

    Args:
        timeout_seconds: Declared timeout; only its size matters to the keep-alive.
    """
    _RELEASE()
    return f"slept with timeout {timeout_seconds}"


def failing_tool(timeout_seconds: int) -> str:
    """Wait for ``_RELEASE``, then fail the way a fan-out whose children overspent does.

    Args:
        timeout_seconds: Declared timeout; only its size matters to the keep-alive.
    """
    _RELEASE()
    raise BudgetExceededError("children spent the budget")


def _run_anthropic_agent(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    script_len: int,
    tools: list[Any] | None = None,
    model_config: dict[str, Any] | None = None,
) -> KISSAgent:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
    agent = KISSAgent("keepalive-test")
    agent.run(
        model_name=anthropic_server.MODEL,
        prompt_template="Call slow_tool once, then finish.",
        tools=tools or [slow_tool],
        max_steps=script_len + 2,
        max_budget=50.0,
        verbose=False,
        model_config=model_config,
    )
    return agent


def _script(timeout_seconds: int) -> list[dict[str, Any]]:
    return [
        anthropic_server.tool_use_message(
            "slow_tool", {"timeout_seconds": timeout_seconds}, 20_000, "toolu_1"
        ),
        anthropic_server.tool_use_message("finish", {"result": "<p>done</p>"}, 21_000, "toolu_2"),
    ]


def _ping_cost() -> float:
    """What one ping of the scripted server costs."""
    usage = anthropic_server.PING_USAGE
    return calculate_cost(
        anthropic_server.MODEL,
        usage["input_tokens"],
        usage["output_tokens"],
        usage["cache_read_input_tokens"],
        usage["cache_creation_input_tokens"],
    )


def test_long_tool_call_pings_the_cache_and_pays_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.3)
    script = _script(600)
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setitem(globals(), "_RELEASE", functools.partial(_pings_received, requests, 3))
        agent = _run_anthropic_agent(monkeypatch, url, len(script))
    steps = [r for r in requests if r.get("stream")]
    pings = [r for r in requests if not r.get("stream")]
    assert len(steps) == 2
    # The tool returns once three pings arrived; a fourth may have been due
    # by the time it is left, never more than the model's cap.
    assert 3 <= len(pings) <= keepalive.keep_alive_max_pings(anthropic_server.MODEL)
    step_one = steps[0]
    for ping in pings:
        # The cached prefix is byte-identical: tools, system, thinking and the
        # messages the step sent, followed by the assistant tool-use turn ...
        assert ping["tools"] == step_one["tools"]
        assert ping.get("system") == step_one.get("system")
        assert ping.get("thinking") == step_one.get("thinking")
        assert ping.get("tool_choice") == step_one.get("tool_choice")
        assert ping["messages"][: len(step_one["messages"])] == step_one["messages"]
        assistant_turn, placeholder = ping["messages"][len(step_one["messages"]) :]
        assert assistant_turn["role"] == "assistant"
        assert assistant_turn["content"][0]["type"] == "tool_use"
        assert assistant_turn["content"][0]["id"] == "toolu_1"
        # ... and one placeholder tool_result answering the in-flight call.
        assert placeholder == {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": KEEP_ALIVE_TEXT}
            ],
        }
        assert ping["max_tokens"] == KEEP_ALIVE_MAX_TOKENS
    # The finish step saw the real tool result, not the placeholder.
    final_messages = steps[1]["messages"]
    assert final_messages[: len(step_one["messages"])] == step_one["messages"]
    real_result = final_messages[-1]["content"][0]
    assert real_result["type"] == "tool_result"
    assert "slept with timeout 600" in str(real_result["content"])
    assert KEEP_ALIVE_TEXT not in str(final_messages)
    assert KEEP_ALIVE_TEXT not in str(agent.model.conversation)
    # Every ping is billed: the budget holds the two steps plus the pings.
    step_cost = sum(
        calculate_cost(anthropic_server.MODEL, turn["prompt_tokens"], 30) for turn in script
    )
    assert agent.budget_used == pytest.approx(step_cost + len(pings) * _ping_cost())
    assert agent.total_tokens_used == sum(t["prompt_tokens"] + 30 for t in script) + len(
        pings
    ) * sum(anthropic_server.PING_USAGE.values())


def test_step_footer_reports_the_generation_cost_not_the_last_pings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The footer appended to the tool results names the step's own model call."""
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.3)
    script = _script(600)
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setitem(globals(), "_RELEASE", functools.partial(_pings_received, requests, 1))
        _run_anthropic_agent(monkeypatch, url, len(script))
    assert [r for r in requests if not r.get("stream")], "the slow tool must be pinged"
    ping_cost = _ping_cost()
    step_one_cost = calculate_cost(anthropic_server.MODEL, script[0]["prompt_tokens"], 30)
    assert f"{ping_cost:.4f}" != f"{step_one_cost:.4f}"
    tool_results = str([r for r in requests if r.get("stream")][1]["messages"][-1])
    assert f"This step's model call: ${step_one_cost:.4f}," in tool_results
    assert f"This step's model call: ${ping_cost:.4f}," not in tool_results
    # The context is the conversation's size after the step's reply too, not
    # the size of the last ping: the compaction and hand-off rules read it.
    ping_tokens = sum(anthropic_server.PING_USAGE.values())
    assert ping_tokens != script[0]["prompt_tokens"] + 30
    assert f"Context: {script[0]['prompt_tokens'] + 30:,}/" in tool_results
    assert f"Context: {ping_tokens:,}/" not in tool_results


def test_short_tool_call_gets_no_ping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.3)
    script = _script(120)
    with anthropic_server.serve(script) as (url, requests):
        agent = _run_anthropic_agent(monkeypatch, url, len(script))
    assert [bool(r.get("stream")) for r in requests] == [True, True]
    step_cost = sum(
        calculate_cost(anthropic_server.MODEL, turn["prompt_tokens"], 30) for turn in script
    )
    assert agent.budget_used == pytest.approx(step_cost)


def test_failed_ping_stops_the_keepalive_and_the_tool_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.3)
    monkeypatch.setitem(globals(), "_RELEASE", _keepalive_ended)
    script = _script(600)
    with anthropic_server.serve(script, ping_status=400) as (url, requests):
        agent = _run_anthropic_agent(monkeypatch, url, len(script))
    pings = [r for r in requests if not r.get("stream")]
    assert len(pings) == 1  # the first ping fails and no second one is sent
    step_cost = sum(
        calculate_cost(anthropic_server.MODEL, turn["prompt_tokens"], 30) for turn in script
    )
    assert agent.budget_used == pytest.approx(step_cost)
    assert "slept with timeout 600" in str(agent.model.conversation)


def test_no_ping_when_prompt_caching_is_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.2)
    monkeypatch.setitem(globals(), "_RELEASE", _keepalive_ended)
    script = _script(600)
    with anthropic_server.serve(script) as (url, requests):
        _run_anthropic_agent(monkeypatch, url, len(script), model_config={"enable_cache": False})
    # Without cache_control there is nothing to keep warm: the model returns
    # None on the first tick and the thread ends.
    assert [bool(r.get("stream")) for r in requests] == [True, True]
    assert all("cache_control" not in r for r in requests)


class _Verdict(BaseModel):
    """A structured-output type, as ``model_config["output_format"]`` carries one."""

    answer: str


def test_output_format_reaches_the_ping_as_the_same_output_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``output_format`` is a parameter of the SDK's ``messages.stream`` only
    # (it becomes ``output_config.format`` on the wire); the ping goes through
    # ``messages.create``, which must send that same ``output_config``.
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.3)
    script = _script(600)
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setitem(globals(), "_RELEASE", functools.partial(_pings_received, requests, 1))
        _run_anthropic_agent(
            monkeypatch,
            url,
            len(script),
            model_config={"output_format": _Verdict, "output_config": {"effort": "low"}},
        )
    steps = [r for r in requests if r.get("stream")]
    pings = [r for r in requests if not r.get("stream")]
    assert steps[0]["output_config"]["format"]["type"] == "json_schema"
    assert steps[0]["output_config"]["effort"] == "low"
    assert pings, "the ping raised instead of being sent"
    for ping in pings:
        assert ping["output_config"] == steps[0]["output_config"]


def test_pings_are_billed_when_the_tool_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.3)
    script = [
        anthropic_server.tool_use_message(
            "failing_tool", {"timeout_seconds": 600}, 20_000, "toolu_1"
        ),
    ]
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setitem(globals(), "_RELEASE", functools.partial(_pings_received, requests, 1))
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
        agent = KISSAgent("keepalive-raise")
        with pytest.raises(BudgetExceededError, match="children spent"):
            agent.run(
                model_name=anthropic_server.MODEL,
                prompt_template="Call failing_tool.",
                tools=[failing_tool],
                max_steps=3,
                max_budget=50.0,
                verbose=False,
            )
    pings = [r for r in requests if not r.get("stream")]
    assert len(pings) >= 1
    step_cost = calculate_cost(anthropic_server.MODEL, 20_000, 30)
    # The pings completed before the tool raised are still in the budget.
    assert agent.budget_used == pytest.approx(step_cost + len(pings) * _ping_cost())


class _SharedBudget:
    """A task's budget of *cap*, shared with agents that spend *others* once the tool runs."""

    def __init__(self, agent: KISSAgent, cap: float, others: float) -> None:
        self.agent = agent
        self.cap = cap
        self.others = others

    def status(self) -> tuple[float, float]:
        """A ``budget_status_hook``: the task's spend and its cap."""
        others = self.others if self.agent.tool_calls_made else 0.0
        return self.agent.budget_used + others, self.cap

    def check(self) -> None:
        """A ``budget_check_hook``."""
        spent, cap = self.status()
        if spent >= cap:
            raise BudgetExceededError("the task's budget is spent")


@pytest.mark.parametrize(
    ("hooks", "others_pings", "sent"),
    [((), 0, 2), (("status", "check"), 1, 1), (("check",), 1, 1), (("check",), 2, 0)],
)
def test_no_ping_is_sent_once_the_budget_is_spent(
    monkeypatch: pytest.MonkeyPatch, hooks: tuple[str, ...], others_pings: int, sent: int
) -> None:
    """A ping is a paid request, billed when the tool returns: the keep-alive counts its
    unbilled pings against the agent's budget and the task's, and asks the
    ``budget_check_hook``, before each.

    The cap leaves room for a ping and a half after the step: the second ping crosses it
    (the overshoot any one request may cause) and no third follows, though the tool runs
    on and ten are allowed.  Of a task's budget that other agents took one ping's worth of
    meanwhile, one ping is left, also when only the check hook is installed (it cannot be
    shown an unbilled ping, so none follows one); of one they spent, none."""
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.05)
    monkeypatch.setitem(globals(), "_RELEASE", _keepalive_ended)
    script = _script(600)
    step_cost = calculate_cost(anthropic_server.MODEL, script[0]["prompt_tokens"], 30)
    cap = step_cost + 1.5 * _ping_cost()
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
        agent = KISSAgent("keepalive-budget")
        shared = _SharedBudget(agent, cap, others_pings * _ping_cost())
        if "status" in hooks:
            agent.budget_status_hook = shared.status
        if "check" in hooks:
            agent.budget_check_hook = shared.check
        with pytest.raises(BudgetExceededError):
            agent.run(
                model_name=anthropic_server.MODEL,
                prompt_template="Call slow_tool once, then finish.",
                tools=[slow_tool],
                max_steps=4,
                max_budget=cap,
                verbose=False,
            )
    pings = [r for r in requests if not r.get("stream")]
    assert len(pings) == sent
    assert agent.budget_used == pytest.approx(step_cost + sent * _ping_cost())


def test_openai_compatible_model_sends_no_ping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.2)
    monkeypatch.setitem(globals(), "_RELEASE", _keepalive_ended)
    script = [
        openai_server.tool_call_body("slow_tool", {"timeout_seconds": 600}, 5000),
        openai_server.finish_body("<p>done</p>"),
    ]
    with openai_server.serve(script) as (url, requests):
        agent = KISSAgent("keepalive-openai")
        agent.run(
            model_name=openai_server.MODEL,
            prompt_template="Call slow_tool once, then finish.",
            tools=[slow_tool, finish],  # the structured finish ``finish_body`` scripts
            max_steps=4,
            max_budget=5.0,
            verbose=False,
            model_config={"base_url": url, "api_key": "local"},
        )
    # keep_prompt_cache_warm() returns None for this adapter: the first tick
    # ends the thread and no extra request reaches the server.
    assert len(requests) == 2
    assert "slept with timeout 600" in str(agent.model.conversation)


def test_keepalive_stops_at_max_pings(monkeypatch: pytest.MonkeyPatch) -> None:
    # The tool runs until the keep-alive ends by itself, so the cap is what
    # limits the count.  The cap is the model's price-derived one (39 pings
    # on claude-fable-5-1); the wall-clock bound brings it down to 10 here.
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_MAX_SECONDS", 0.5)
    monkeypatch.setitem(globals(), "_RELEASE", _keepalive_ended)
    assert keepalive.keep_alive_max_pings(anthropic_server.MODEL) == 10
    script = _script(600)
    with anthropic_server.serve(script) as (url, requests):
        _run_anthropic_agent(monkeypatch, url, len(script))
    pings = [r for r in requests if not r.get("stream")]
    assert len(pings) == 10


def test_ping_cap_follows_the_models_prices() -> None:
    """Break-even pings = 0.8 x (write - read) / read, at least 1, at most 4 hours' worth."""
    # claude-fable-5-1: read $0.25/M, write $12.5/M -> 0.8 x 49 = 39.
    assert keepalive.keep_alive_max_pings("claude-fable-5-1") == 39
    # gpt-6-astra reads at 0.1x: 0.8 x 11.5 -> 9.
    assert keepalive.keep_alive_max_pings("gpt-6-astra") == 9
    # No cache-write price: the input price is the rewrite price.
    assert keepalive.keep_alive_max_pings("gemini-3.5-flash") == 7
    assert keepalive.keep_alive_max_pings("no-such-model") == keepalive.KEEP_ALIVE_MAX_PINGS
    assert keepalive.keep_alive_max_pings("claude-fable-5-1") <= (
        keepalive.KEEP_ALIVE_MAX_SECONDS / keepalive.KEEP_ALIVE_INTERVAL_SECONDS
    )


class _SlowBudgetCheck:
    """A ``may_ping`` that allows the ping, answering only once :attr:`answer_at` is set."""

    def __init__(self) -> None:
        self.asked = threading.Event()
        self.answer_at = threading.Event()

    def __call__(self, pings: list[Any]) -> bool:
        self.asked.set()
        return self.answer_at.wait(10)


@pytest.mark.parametrize("ended_by", ["tool-return", "task-stop"])
def test_no_ping_follows_a_budget_check_the_tool_call_ended_during(ended_by: str) -> None:
    """The budget hooks are asked on the ping thread and can take a while.  A tool call that
    returned meanwhile, or a task stopped meanwhile, gets no ping: a paid request that keeps
    nothing warm, and one the agent would wait for."""
    task_stop = threading.Event()
    check = _SlowBudgetCheck()
    with anthropic_server.serve([]) as (url, requests):
        model = AnthropicModel(anthropic_server.MODEL, api_key="local")
        model.client = Anthropic(api_key="local", base_url=url, max_retries=0)
        model.conversation = [{"role": "user", "content": "Keep the local test cache warm"}]
        stop_signal.set_thread_stop_event(task_stop)
        try:
            keep_alive = PromptCacheKeepAlive(
                model, {}, [], time.time() - 300, max_pings=1, may_ping=check
            )
        finally:
            stop_signal.set_thread_stop_event(None)
        check.answer_at = keep_alive._stop if ended_by == "tool-return" else task_stop
        with keep_alive:
            assert check.asked.wait(10), "the keep-alive never asked whether it may ping"
            if ended_by == "task-stop":
                task_stop.set()
    assert requests == []


def _stop_inside_the_keepalives_start(
    then: Any, frame: FrameType | None, event: str, arg: Any
) -> None:
    """Profile hook: a Stop lands inside the keep-alive's ``Thread.start()``; *then* takes over."""
    if event != "c_return" or arg is not _thread.start_joinable_thread:
        return
    while frame is not None and frame.f_code is not PromptCacheKeepAlive.__enter__.__code__:
        frame = frame.f_back
    if frame is not None:
        sys.setprofile(then)
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


def _run_stopped_agent(
    monkeypatch: pytest.MonkeyPatch, url: str, hook: Any, outcome: list[BaseException]
) -> None:
    """Run the agent of ``_script`` with the profile *hook*; record what ended the run.

    The profiler in place before (a debugger's, a coverage tool's) is put back afterwards.
    """
    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        _run_anthropic_agent(monkeypatch, url, 2)
    except BaseException as e:  # the Stop is a KeyboardInterrupt
        outcome.append(e)
    finally:
        sys.setprofile(previous)


@pytest.mark.parametrize(
    "hook",
    [
        stop_as_it_takes_its_lock(threading.Event.set, PromptCacheKeepAlive.stop),
        functools.partial(
            _stop_inside_the_keepalives_start,
            stop_as_it_takes_its_lock(threading.Event.set, PromptCacheKeepAlive.__enter__),
        ),
    ],
    ids=["leaving-the-tool-call", "entering-after-a-first-stop"],
)
def test_a_stop_as_the_keepalive_sets_its_stop_event_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, hook: Any
) -> None:
    """A Stop delivered where ``Event.set`` has taken the event's lock is raised once the
    event is set.  Raised there, it left the lock held by the unwinding agent thread, whose
    next ``stop()`` (the agent repeats it in a ``finally``) then blocked on it for good, as
    did the ping thread: the task never ended."""
    monkeypatch.setitem(globals(), "_RELEASE", functools.partial(time.sleep, 0.0))
    known = threading.enumerate()
    outcome: list[BaseException] = []
    with anthropic_server.serve(_script(600)) as (url, _requests):
        task = threading.Thread(
            target=_run_stopped_agent, args=(monkeypatch, url, hook, outcome), daemon=True
        )
        task.start()
        task.join(30)
        assert not task.is_alive(), "the agent thread is blocked in the keep-alive's stop()"
    assert [type(e) for e in outcome] == [KeyboardInterrupt]
    pingers = [t for t in threading.enumerate() if t.name == "prompt-cache-keepalive"]
    assert not [t for t in pingers if t not in known], "the ping thread outlived the run"


def _stop_as_a_ping_is_billed(
    agents: list[KISSAgent], frame: FrameType | None, event: str, arg: Any
) -> None:
    """Profile hook: a Stop lands where the agent emits the ``llm_call`` event of a ping."""
    if (
        event == "call"
        and frame is not None
        and frame.f_code is KISSAgent._print_llm_call.__code__
        and frame.f_back is not None
        and frame.f_back.f_code is KISSAgent._execute_tool_keeping_cache_warm.__code__
    ):
        agents.append(frame.f_locals["self"])
        sys.setprofile(None)
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


def test_a_stop_as_a_ping_is_billed_leaves_the_steps_usage_and_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The step's usage and context size are restored when a Stop ends the pings' billing:
    restored after the loop that bills them, they stayed those of the ping being billed."""
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.3)
    agents: list[KISSAgent] = []
    outcome: list[BaseException] = []
    hook = functools.partial(_stop_as_a_ping_is_billed, agents)
    with anthropic_server.serve(_script(600)) as (url, requests):
        monkeypatch.setitem(globals(), "_RELEASE", functools.partial(_pings_received, requests, 1))
        _run_stopped_agent(monkeypatch, url, hook, outcome)
    assert [type(e) for e in outcome] == [KeyboardInterrupt]
    (agent,) = agents
    assert agent.context_tokens_used == 20_000 + 30
    assert agent.last_call_usage is not None
    step_cost = calculate_cost(anthropic_server.MODEL, 20_000, 30)
    assert agent.last_call_usage["cost"] == pytest.approx(step_cost)
    assert step_cost != pytest.approx(_ping_cost())
