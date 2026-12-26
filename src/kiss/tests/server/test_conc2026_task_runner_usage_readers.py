# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The server's usage readers and reset must be coherent, never torn.

Round-3 review (``tmp/review3-core-sorcar.md``) findings 2 and 3:

* ``task_runner._subtask_metrics`` read a ``RelentlessAgent``'s
  counters through three independent property reads.  A server-thread
  abandoned-subagent reclaim attributing concurrently could land
  between two reads, so the helper returned an impossible mix (old
  tokens with new budget/steps) — and its output is PERSISTED
  (task-history extras) and BROADCAST (failure result banners), so a
  torn read is never repaired.
* ``task_runner._zero_usage_counters`` reset a reused agent through
  three property setters — three separate transactions — so a racing
  attribution produced mixed states like ``(0.0, 800, 0)``.

Both now go through the agent's append-only usage ledger:
``usage_snapshot()`` sums ONE ledger reference and ``reset_usage()``
swaps in a fresh ledger with one atomic store, so every observable
state is a coherent prefix of the accounting history.  Plain
agent-shaped objects keep the per-attribute fallbacks.

All tests drive the real helpers on real agents with real threads.  No
mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

import threading
import time
from functools import partial

from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.server.task_runner import _subtask_metrics, _zero_usage_counters
from kiss.tests.agents.sorcar.test_conc2026_usage_ledger_round5 import _executor_with_spend
from kiss.tests.server.pause import Pause, on_thread

#: Generous bound for operations that must terminate promptly.
_WAIT = 30.0


def _assert_coherent(metrics: tuple[int, float, int]) -> None:
    """Assert *metrics* is k sessions of exactly (100 tokens, 1.0 cost, 3 steps)."""
    tokens, cost, steps = metrics
    assert tokens % 100 == 0, metrics
    k = tokens // 100
    assert steps == 3 * k, metrics
    assert abs(cost - float(k)) < 1e-9, metrics


def test_subtask_metrics_never_torn_under_banking_storm() -> None:
    """Every ``_subtask_metrics`` read mid-storm is a coherent triple.

    Four threads bank distinct sessions of exactly (1.0, 100, 3) each
    while the main thread reads continuously.  Any coherent read
    satisfies ``tokens == 100*k``, ``cost == k`` and ``steps == 3*k``
    for one k (sums of 1.0 are exact in binary floating point); the
    pre-fix independent property reads produced mixed k's.
    """
    agent = RelentlessAgent("storm-metrics")
    banks_per_thread = 100
    barrier = threading.Barrier(5, timeout=_WAIT)
    errors: list[BaseException] = []

    def storm(worker: int) -> None:
        try:
            barrier.wait()
            for i in range(banks_per_thread):
                agent._accumulate_usage(_executor_with_spend(f"w{worker}-s{i}", 1.0, 100, 3))
        except BaseException as exc:  # surfaced by the assertion below
            errors.append(exc)

    bankers = [threading.Thread(target=storm, args=(w,), daemon=True) for w in range(4)]
    try:
        for banker in bankers:
            banker.start()
        barrier.wait()
        deadline = time.monotonic() + _WAIT
        while any(banker.is_alive() for banker in bankers) and time.monotonic() < deadline:
            _assert_coherent(_subtask_metrics(agent))
    finally:
        barrier.abort()  # a banker still waiting (a partial start) leaves at once
        for banker in bankers:
            if banker.ident is not None:
                banker.join(timeout=_WAIT)
    assert not any(banker.is_alive() for banker in bankers)
    assert errors == []
    total = 4 * banks_per_thread
    assert _subtask_metrics(agent) == (100 * total, float(total), 3 * total)


def test_subtask_metrics_reads_whole_snapshot_after_attribution() -> None:
    """The round-3 torn-reader interleaving now yields a coherent triple.

    The reviewer paused ``_subtask_metrics`` between its token and cost
    reads, attributed one coherent (2.0, 200, 2), and observed the
    impossible ``(100, 3.0, 3)``.  The reader now takes its ONE
    snapshot after the resume, so the same interleaving — reader
    paused at the snapshot boundary, one concurrent attribution —
    returns the full post-attribution triple.
    """
    agent = RelentlessAgent("terminal-reader")
    agent._attribute_usage(1.0, 100, 1)
    outcome: dict[str, tuple[int, float, int]] = {}

    def read_metrics() -> None:
        outcome["metrics"] = _subtask_metrics(agent)

    reader = threading.Thread(target=read_metrics, daemon=True)
    snapshot = RelentlessAgent.usage_snapshot.__code__
    with Pause(snapshot, partial(on_thread, reader)) as pause:
        reader.start()
        try:
            assert pause.paused.wait(timeout=_WAIT), "reader never reached the snapshot"
            agent._attribute_usage(2.0, 200, 2)
            assert agent.usage_snapshot() == (3.0, 300, 3)
        finally:
            pause.release()
            reader.join(timeout=_WAIT)
    assert not reader.is_alive()
    assert not pause.expired
    assert outcome["metrics"] == (300, 3.0, 3), f"torn terminal metrics: {outcome['metrics']}"


def test_subtask_metrics_step_fallback_and_plain_agents() -> None:
    """Step fallback and non-snapshot agents keep their exact semantics."""
    # RelentlessAgent whose sessions reported zero steps: fall back to
    # the live step_count, exactly as for plain agents.
    agent = RelentlessAgent("no-steps")
    agent._attribute_usage(1.0, 100, 0)
    agent.step_count = 7
    assert _subtask_metrics(agent) == (100, 1.0, 7)
    # Plain KISSAgent: per-attribute reads.
    plain = _executor_with_spend("plain", 2.0, 20, 5)
    assert _subtask_metrics(plain) == (20, 2.0, 5)
    # A nulled agent yields zeros.
    assert _subtask_metrics(None) == (0, 0.0, 0)


def test_zero_usage_counters_reset_is_never_torn_by_attribution() -> None:
    """The round-3 torn-reset interleaving now yields only coherent states.

    The reviewer paused the reset between its token and budget setters,
    attributed one coherent (8.0, 800, 24), and the final state was the
    impossible mix ``(0.0, 800, 0)``.  The reset is now ONE atomic
    ledger swap: pausing the resetter thread just before the swap and
    attributing concurrently must end in a coherent state — here the
    attribution lands in the pre-reset epoch and the swap discards it
    wholesale (attribution-then-reset), never a mix.
    """
    agent = RelentlessAgent("server-reset")
    agent._attribute_usage(5.0, 500, 15)
    resetter = threading.Thread(target=_zero_usage_counters, args=(agent,), daemon=True)
    with Pause(RelentlessAgent.reset_usage.__code__, partial(on_thread, resetter)) as pause:
        resetter.start()
        try:
            assert pause.paused.wait(timeout=_WAIT), "reset never reached the ledger swap"
            # Nothing is zeroed yet — the pre-fix partial state (5.0, 0, 15)
            # can no longer exist.
            assert agent.usage_snapshot() == (5.0, 500, 15)
            agent._attribute_usage(8.0, 800, 24)
            assert agent.usage_snapshot() == (13.0, 1300, 39)
        finally:
            pause.release()
            resetter.join(timeout=_WAIT)
    assert not resetter.is_alive()
    assert not pause.expired
    assert agent.usage_snapshot() == (0.0, 0, 0), (
        f"reset left a mixed state: {agent.usage_snapshot()}"
    )
    assert agent.step_count == 0


def test_zero_usage_counters_then_attribution_lands_whole() -> None:
    """An attribution after the reset carries its whole triple."""
    agent = RelentlessAgent("reset-then-attribute")
    agent._attribute_usage(5.0, 500, 15)
    _zero_usage_counters(agent)
    assert agent.usage_snapshot() == (0.0, 0, 0)
    agent._attribute_usage(8.0, 800, 24)
    assert agent.usage_snapshot() == (8.0, 800, 24)


def test_zero_usage_counters_plain_kiss_agent() -> None:
    """A plain KISSAgent is zeroed through its own atomic ``reset_usage``."""
    plain = _executor_with_spend("plain", 2.0, 20, 5)
    plain.tool_calls_made = 3
    _zero_usage_counters(plain)
    assert plain.usage_snapshot() == (0.0, 0, 0)
    assert plain.step_count == 0
    assert plain.tool_calls_made == 0
