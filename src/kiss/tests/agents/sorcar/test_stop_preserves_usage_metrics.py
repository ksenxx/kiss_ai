# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: a stop must not zero the task's usage metrics.

The ``kiss-web`` daemon stops a task by injecting ``KeyboardInterrupt``
into the agent thread. ``RelentlessAgent.perform_task`` folded the live
executor session's spend into ``agent.budget_used`` /
``agent.total_tokens_used`` / ``agent.total_steps`` on
``BudgetExceededError`` and on ``except Exception`` — but a
``KeyboardInterrupt`` is a ``BaseException``, so it propagated WITHOUT
:meth:`RelentlessAgent._accumulate_usage`. The task runner's
``_subtask_metrics`` then read zeros, and the "Task stopped by user"
``result`` event (and the persisted ``task_history`` row) reported
``$0.0000`` / 0 tokens for a task that had burned real money — the
chat page showed "Cost $0.00".

This test drives a real :class:`RelentlessAgent` against the scripted
local chat-completions server (``local_model_server``).
A registered tool raises ``KeyboardInterrupt`` on its second call —
exactly how a stop surfaces mid-step (``KISSAgent``'s tool wrapper
catches only ``(Exception, SystemExit)``, so the interrupt propagates
like the watchdog's injection). No mocks, patches, fakes, or doubles.
"""

from __future__ import annotations

import json
import tempfile
import threading

import pytest

from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core.models.model_info import calculate_cost
from kiss.server.task_runner import _subtask_metrics, inject_keyboard_interrupt
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    ScriptedHandler,
    serve,
    tool_call_body,
)

_PROMPT_TOKENS = 1000
_COMPLETION_TOKENS = 100

_poke_calls: dict[str, int] = {"count": 0}
_lock = threading.Lock()


def poke() -> str:
    """No-op tool; raises ``KeyboardInterrupt`` on its second call.

    Returns:
        A fixed acknowledgement string on the first call.

    Raises:
        KeyboardInterrupt: On the second and later calls, standing in
            for the daemon's stop injection landing inside a tool.
    """
    with _lock:
        _poke_calls["count"] += 1
        n = _poke_calls["count"]
    if n >= 2:
        raise KeyboardInterrupt("user stop")
    return "ok"


def _call_body(name: str, arguments: dict[str, str]) -> bytes:
    """A chat completion calling tool *name* with this module's token usage."""
    return tool_call_body(name, arguments, _PROMPT_TOKENS, _COMPLETION_TOKENS)


class TestStopPreservesUsageMetrics:
    """A ``KeyboardInterrupt`` exit must keep the run's real usage."""

    def test_interrupt_keeps_cost_tokens_and_steps(self) -> None:
        """Interrupt the executor mid-run and verify the counters.

        The model answers every call with a ``poke`` tool call; the
        tool raises ``KeyboardInterrupt`` on its second invocation, so
        the executor makes exactly two paid HTTP calls before the
        interrupt unwinds ``RelentlessAgent.run``. The agent's grand
        totals — the very counters ``_subtask_metrics`` feeds into the
        stopped task's ``result`` event and ``task_history`` row —
        must reflect both calls.
        """
        with _lock:
            _poke_calls["count"] = 0
        agent = RelentlessAgent("stop-preserves-usage")
        with (
            tempfile.TemporaryDirectory() as td,
            serve([_call_body("poke", {})]) as (url, requests),
            pytest.raises(KeyboardInterrupt),
        ):
            agent.run(
                model_name=MODEL,
                prompt_template="Keep poking.",
                max_steps=50,
                max_budget=1.00,
                max_sub_sessions=1,
                work_dir=td,
                verbose=False,
                tools=[poke],
                model_config={"base_url": url, "api_key": "test-key"},
            )

        http_calls = len(requests)
        with _lock:
            poke_calls = _poke_calls["count"]
        assert poke_calls == 2, "the tool must have been interrupted mid-run"
        assert http_calls >= 2, "the executor must have made paid calls"

        cost_per_call = calculate_cost(MODEL, _PROMPT_TOKENS, _COMPLETION_TOKENS)
        expected_cost = http_calls * cost_per_call
        expected_tokens = http_calls * (_PROMPT_TOKENS + _COMPLETION_TOKENS)

        assert agent.budget_used == pytest.approx(expected_cost, rel=1e-6), (
            f"stop lost the live session's spend: budget_used="
            f"{agent.budget_used}, expected {expected_cost}"
        )
        assert agent.total_tokens_used == expected_tokens

        # The exact values the task runner broadcasts in the stopped
        # task's `result` event and persists on the task_history row.
        tokens, cost, steps = _subtask_metrics(agent)
        assert cost == pytest.approx(expected_cost, rel=1e-6)
        assert tokens == expected_tokens
        assert steps >= 2, "both completed steps must be counted"


def poke_forever() -> str:
    """No-op tool that always succeeds (keeps the executor looping).

    Returns:
        A fixed acknowledgement string.
    """
    return "ok"


class _StopDuringSummarizerHandler(ScriptedHandler):
    """Executor calls loop on ``poke_forever``; the summarizer's call is parked.

    The summarizer's request sets :attr:`started` and is answered only
    once the test sets :attr:`release`: the test injects
    ``KeyboardInterrupt`` while the agent thread waits for that reply,
    and the interrupt materializes as the thread resumes running
    bytecode, inside the summarizer's session.

    :attr:`gate` makes the handoff atomic: the test injects and sets
    :attr:`release` under it, and the handler decides under it whether
    its wait expired (:attr:`expired`, no reply), so an injection is
    either made while the reply is still withheld or refused.
    """

    started = threading.Event()
    release = threading.Event()
    expired = threading.Event()
    gate = threading.Lock()

    def do_POST(self) -> None:  # noqa: N802
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        cls = type(self)
        with cls.lock:
            cls.requests.append(json.loads(raw))
        if b"Summarizer" in raw:
            cls.started.set()
            cls.release.wait(timeout=60)
            with cls.gate:
                if not cls.release.is_set():
                    cls.expired.set()
            if cls.expired.is_set():
                self.close_connection = True
                return
            body = _call_body("finish", {"result": "summary-from-test"})
        else:
            body = _call_body("poke_forever", {})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _is_summarizer(request: dict) -> bool:
    """Whether a recorded request body is the summarizer's."""
    return "Summarizer" in json.dumps(request)


class TestStopDuringSummarizerPreservesUsage:
    """A stop landing in the failed-session summarizer keeps the spend."""

    def test_interrupt_during_summarizer_keeps_executor_cost(self) -> None:
        """Inject the stop while the summarizer's model call is parked.

        With ``max_steps=3`` the executor exceeds its step limit, so
        ``perform_task`` enters the summarizer branch. The daemon's
        Stop watchdog injects ``KeyboardInterrupt`` into the agent
        thread with ``PyThreadState_SetAsyncExc`` — this test does
        exactly the same (no mocks) while the summarizer's HTTP call is
        parked server-side, so the interrupt lands inside the
        summarizer session. Before the fix, the FAILED executor
        session's spend was banked only after the summarizer returned,
        and the interrupt lost it: the stopped task reported only the
        summarizer's own usage (or nothing).
        """
        agent = RelentlessAgent("stop-during-summarizer")
        outcome: dict[str, BaseException | None] = {"exc": None}
        # Set under ``handler.gate``: an injection after it is refused.
        worker_done = threading.Event()
        # Fresh events per run: the class-level ones would stay set.
        handler: type[_StopDuringSummarizerHandler] = type(
            "Handler",
            (_StopDuringSummarizerHandler,),
            {
                "started": threading.Event(),
                "release": threading.Event(),
                "expired": threading.Event(),
                "gate": threading.Lock(),
            },
        )

        def run_agent(td: str, url: str) -> None:
            """Run the agent in a worker thread, capturing its exit."""
            try:
                agent.run(
                    model_name=MODEL,
                    prompt_template="Keep poking.",
                    max_steps=3,
                    max_budget=1.00,
                    max_sub_sessions=1,
                    work_dir=td,
                    verbose=False,
                    tools=[poke_forever],
                    model_config={"base_url": url, "api_key": "test-key"},
                )
            except BaseException as exc:  # noqa: BLE001 — capture for asserts
                outcome["exc"] = exc
            finally:
                with handler.gate:
                    worker_done.set()

        with tempfile.TemporaryDirectory() as td, serve([], handler) as (url, requests):
            worker = threading.Thread(target=run_agent, args=(td, url))
            worker.start()
            try:
                assert handler.started.wait(timeout=60), (
                    "the summarizer never called the model — the test cannot "
                    "exercise the stop-during-summarizer path"
                )
                # The summarizer's reply waits for ``release``: inject now,
                # exactly like the daemon's stop watchdog.  Under the gate
                # the reply cannot be sent and the worker cannot finish.
                assert worker.ident is not None
                with handler.gate:
                    assert not handler.expired.is_set(), "the summarizer gate expired"
                    assert not worker_done.is_set(), "the worker finished early"
                    res = inject_keyboard_interrupt(worker.ident)
                    handler.release.set()
                assert res == 1, "async exception injection must hit one thread"
            finally:
                handler.release.set()
                worker.join(timeout=60)
            assert not worker.is_alive(), "agent thread must have exited"

        assert isinstance(outcome["exc"], KeyboardInterrupt), (
            f"the stop must unwind the agent, got {outcome['exc']!r}"
        )

        executor_calls = sum(1 for request in requests if not _is_summarizer(request))
        assert executor_calls >= 3, "the executor must have made paid calls"

        cost_per_call = calculate_cost(MODEL, _PROMPT_TOKENS, _COMPLETION_TOKENS)
        executor_cost = executor_calls * cost_per_call
        # The failed session is banked BEFORE the summarizer runs, so
        # the interrupt cannot lose it. The summarizer's own partial
        # spend may or may not have been counted by injection time,
        # hence >= rather than ==.
        assert agent.budget_used >= executor_cost * (1 - 1e-6), (
            f"stop during the summarizer lost the failed session's spend: "
            f"budget_used={agent.budget_used}, executor portion "
            f"{executor_cost}"
        )
        assert agent.total_tokens_used >= executor_calls * (
            _PROMPT_TOKENS + _COMPLETION_TOKENS
        )
