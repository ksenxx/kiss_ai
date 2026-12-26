# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Usage accounting must be exact-once, coherent, and deadlock-free.

``RelentlessAgent.perform_task``'s session try block calls
``_accumulate_usage(executor)`` on its success path AND in its
``except BaseException`` handler before re-raising.  The server's stop
watchdog injects ``KeyboardInterrupt`` asynchronously
(``PyThreadState_SetAsyncExc``), which can land between ANY two
bytecodes of the first call.  The accounting state is an APPEND-ONLY
ledger of immutable ``_UsageEvent`` records: committing is one atomic
``list.append``, duplicates of one session share a retry-stable
``source`` identity and count once on read, and a reset swaps in a fresh
ledger with one ``STORE_ATTR``.  No lock, no compare-and-swap — so no
injection can leak a lock, no delayed writer can overwrite another
writer's commit, and no reader can observe a torn triple.

The round-3 review (``tmp/review3-core-sorcar.md``) demonstrated three
defects of the previous lock+CAS design that the ledger removes by
construction, each regression-tested here:

1. A healthy publisher delayed between its identity check and its
   store overwrote every publication completed during its pause
   (``test_banking_storm_with_delayed_publisher_loses_nothing``), and
   after one injected ``KeyboardInterrupt`` a later session bank that
   RETURNED SUCCESSFULLY was permanently erased by the interrupted
   publisher's stale store
   (``test_interrupted_bank_then_concurrent_banks_lose_nothing``).
2. Terminal readers tore the triple across separate property reads
   (the server-side readers are covered in
   ``kiss/tests/server/test_conc2026_task_runner_usage_readers.py``;
   the in-process abandoned-child reclaim that was pinned here is gone
   with the thread fan-out engine).
3. A reset racing an attribution produced mixed states
   (``test_reset_lands_wholly_before_or_after_attribution`` and
   ``test_attribution_holding_old_epoch_is_discarded_by_reset``).

All tests drive the real classes — real threads, real injected
``KeyboardInterrupt``s at every opcode boundary of the real banking
path, and a real ``SorcarAgent.run`` over a local HTTP model server.
No mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

import json
import threading
import time
import types
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from kiss.agents.sorcar import relentless_agent
from kiss.agents.sorcar.relentless_agent import (
    RelentlessAgent,
    _SeenSources,
    _UsageEvent,
)
from kiss.agents.sorcar.sorcar_agent import (
    SorcarAgent,
    _attribute_sub_usage,
    _ClassifierSpend,
)
from kiss.core.kiss_agent import KISSAgent
from kiss.core.printer import Printer
from kiss.tests.agents.sorcar.test_conc2026_usage_ledger_round5 import (
    _codes_with_nested,
    _executor_with_spend,
    _release,
    _run_with_injection_at,
    _start_paused,
    _unvisited,
)
from kiss.tests.core.test_budget_enforcement_e2e import _CHEAP, _tool_call_response
from kiss.tests.server.parallel_agent_harness import StandInModelServer

#: Generous bound for operations that must terminate promptly; the
#: pre-fix defects blocked forever or lost spend, so any completion
#: within this bound distinguishes fixed from broken.
_WAIT = 30.0


def _session_records(agent: RelentlessAgent, executor: KISSAgent) -> list[_UsageEvent]:
    """Return the ledger records banked for *executor*'s session."""
    key = executor.__dict__.get("_usage_session_key")
    return [
        event
        for event in agent._usage_ledger.records
        if key is not None and event.source == key
    ]


#: The functions of the whole banking path: ``_accumulate_usage`` (key,
#: dedup scan, source read), ``_session_key`` (retry-stable key
#: assignment), ``_usage_ledger_object`` (lazy epoch access), the
#: dedup scan ``_ledger_totals_and_banked`` -> ``_fold_suffix`` (and the
#: folded-source lookup), ``_session_usage`` -> the executor's
#: ``usage_snapshot`` (the atomic source read), ``_commit_usage_event``
#: (the append) and the ``_UsageEvent`` record constructor.  A stop can
#: land between any two bytecodes of ANY of them, so the sweep injects
#: in all of them and asserts it reached each one.  The compaction a
#: commit may trigger is swept by the round-7 interrupted-compaction
#: test on a threshold-ready ledger; a fresh ledger never compacts.
_BANKING_FUNCTIONS = [
    RelentlessAgent._accumulate_usage,
    RelentlessAgent._usage_ledger_object,
    RelentlessAgent._commit_usage_event,
    KISSAgent.usage_snapshot,
    relentless_agent._session_key,
    relentless_agent._session_usage,
    relentless_agent._ledger_totals_and_banked,
    relentless_agent._fold_suffix,
    _SeenSources.__contains__,
    _UsageEvent.__new__,
]
_BANKING_CODES = _codes_with_nested(_BANKING_FUNCTIONS)


def _barrier_run(
    barrier: threading.Barrier,
    target: Callable[[], object],
    errors: list[BaseException],
) -> None:
    """Wait for every worker, run *target*, and record any failure."""
    try:
        barrier.wait()
        target()
    except BaseException as exc:  # noqa: BLE001 — re-raised by the caller
        errors.append(exc)
        barrier.abort()


def _run_concurrently(targets: Sequence[Callable[[], object]]) -> None:
    """Run *targets* on daemon threads released together by one barrier.

    The barrier carries a deadline and is aborted when a start or a
    worker fails, every started worker is joined on every exit path,
    and a worker's own exception is raised here rather than lost.
    """
    barrier = threading.Barrier(len(targets), timeout=_WAIT)
    errors: list[BaseException] = []
    threads = [
        threading.Thread(target=_barrier_run, args=(barrier, t, errors), daemon=True)
        for t in targets
    ]
    try:
        for thread in threads:
            thread.start()
    except BaseException:
        barrier.abort()
        raise
    finally:
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=_WAIT)
    assert not any(t.is_alive() for t in threads), "a worker hung"
    if errors:
        raise errors[0]


def _bank_with_injection_at(
    boundary: int,
    make_agent: Callable[[], RelentlessAgent],
    visited: set[types.CodeType],
) -> tuple[bool, bool, RelentlessAgent]:
    """Bank one executor, injecting one KeyboardInterrupt at an opcode boundary.

    Runs ``_accumulate_usage`` under ``sys.settrace`` with opcode
    tracing enabled for every banking-path code object and raises one
    real ``KeyboardInterrupt`` at the ``boundary``-th opcode event —
    the exact delivery model of ``PyThreadState_SetAsyncExc``.  On
    interruption it performs exactly the recovery call
    ``perform_task``'s ``except BaseException`` handler makes, and
    asserts the totals are exact-once (one ledger record for the
    session) afterwards.

    Args:
        boundary: Ordinal of the opcode event at which to inject.
        make_agent: Factory for the agent under test (RelentlessAgent
            or SorcarAgent).
        visited: Collects every banking-path code object the traced
            bank entered.

    Returns:
        ``(injected, committed_before_recovery, agent)``.
    """
    agent = make_agent()
    executor = _executor_with_spend("s0", 1.25, 100, 3)
    injected, interrupted = _run_with_injection_at(
        partial(agent._accumulate_usage, executor), _BANKING_CODES, boundary, visited,
    )
    assert interrupted == injected, f"boundary {boundary}: injection was swallowed"
    committed_before_recovery = False
    if interrupted:
        committed_before_recovery = len(_session_records(agent, executor)) == 1
        # perform_task's except-BaseException recovery call.  It must
        # neither double-count nor lose the session's spend, whether
        # the injection landed before or after the atomic append.
        agent._accumulate_usage(executor)
    assert agent.usage_snapshot() == (1.25, 100, 3), (
        boundary, agent.usage_snapshot(),
    )
    assert len(_session_records(agent, executor)) == 1, (
        boundary, _session_records(agent, executor),
    )
    return injected, committed_before_recovery, agent


def _agent_after_one_interrupted_bank(
    make_agent: Callable[[], RelentlessAgent],
) -> RelentlessAgent:
    """Return an agent that survived one injected stop inside a real bank."""
    injected, _committed, agent = _bank_with_injection_at(0, make_agent, set())
    assert injected, "boundary 0 must inject before the commit"
    return agent


def _attribute_and_signal(agent: RelentlessAgent, done: threading.Event) -> None:
    """Attribute one multi-dimensional delta, then signal completion."""
    agent._attribute_usage(0.25, 10, 1)
    done.set()


def test_one_injection_at_every_opcode_boundary_banks_exactly_once() -> None:
    """One injected stop at ANY opcode boundary: exact-once, no deadlock.

    Sweeps every opcode boundary of the real banking path.  At each
    one, a real ``KeyboardInterrupt`` unwinds the first bank and the
    recovery call re-banks; the totals must be exact and the ledger
    must hold exactly ONE record for the session at EVERY boundary
    (asserted inside the harness).  Both interruption classes must
    occur (before the atomic append: recovery banks the full amount
    once; after: recovery finds the session record and no-ops), and
    after every injection a multi-dimensional attribution — what
    ``SorcarAgent.run``'s mandatory ``finally`` performs via
    ``_fold_classifier_usage`` — must terminate and be exact.
    """
    boundary = 0
    saw_pre_commit = False
    saw_post_commit = False
    visited: set[types.CodeType] = set()
    while True:
        injected, committed, agent = _bank_with_injection_at(
            boundary, lambda: RelentlessAgent("t"), visited,
        )
        if not injected:
            break
        saw_pre_commit = saw_pre_commit or not committed
        saw_post_commit = saw_post_commit or committed
        finished = threading.Event()
        waiter = threading.Thread(
            target=_attribute_and_signal, args=(agent, finished), daemon=True,
        )
        waiter.start()
        waiter.join(timeout=_WAIT)
        assert finished.is_set(), (
            f"attribution after the injection at boundary {boundary} hung"
        )
        assert agent.usage_snapshot() == (1.5, 110, 4), (
            boundary, agent.usage_snapshot(),
        )
        boundary += 1
    assert boundary > 0
    assert saw_pre_commit, "no injection landed before the commit"
    assert saw_post_commit, "no injection landed after the commit"
    missing = _unvisited(_BANKING_FUNCTIONS, visited)
    assert not missing, f"the sweep never entered {missing}"


def test_banking_storm_with_delayed_publisher_loses_nothing() -> None:
    """A delayed publisher can never erase completed publications.

    Round-3 reproduction A, rewritten to assert fixed behavior: under
    the lock+CAS design, one HEALTHY publisher paused between its
    identity check and its store overwrote every publication completed
    during its pause (four banks' $8 collapsed back to $1).  With the
    append-only ledger the delayed banker holds only a list reference:
    eight concurrent banks append eight records it cannot disturb, and
    its own resume appends a ninth — nothing is lost, in any order.
    """
    agent = RelentlessAgent("delayed-holder")
    delayed_executor = _executor_with_spend("delayed", 1.0, 100, 3)
    delayed, resume, errors = _start_paused(
        lambda: agent._accumulate_usage(delayed_executor),
        RelentlessAgent._usage_ledger_object.__code__,
        "return",
    )
    executors = [_executor_with_spend(f"s{i}", 1.0, 100, 3) for i in range(8)]
    try:
        _run_concurrently([partial(agent._accumulate_usage, e) for e in executors])
        before_delayed_resumes = agent.usage_snapshot()
        assert before_delayed_resumes == (8.0, 800, 24), before_delayed_resumes
    finally:
        _release(delayed, resume, errors)
    assert agent.usage_snapshot() == (9.0, 900, 27), (
        f"delayed publisher erased completed publications: "
        f"{agent.usage_snapshot()}"
    )
    for executor in [delayed_executor, *executors]:
        assert len(_session_records(agent, executor)) == 1


def test_interrupted_bank_then_concurrent_banks_lose_nothing() -> None:
    """After one injected stop, later concurrent session banks all stick.

    Round-3 reproduction B, rewritten to assert fixed behavior: under
    the lock+CAS design one injected ``KeyboardInterrupt`` leaked the
    usage lock, and a later session bank that RETURNED SUCCESSFULLY
    (totals and banked mark visible) was then permanently erased by the
    other publisher's stale store.  With the ledger, the delayed first
    bank appends its own record and cannot overwrite the second bank's.
    """
    agent = _agent_after_one_interrupted_bank(
        lambda: RelentlessAgent("one-interrupt"),
    )
    assert agent.usage_snapshot() == (1.25, 100, 3)

    first_executor = _executor_with_spend("first-later-session", 1.0, 10, 1)
    second_executor = _executor_with_spend("second-later-session", 2.0, 20, 2)

    first, resume, errors = _start_paused(
        lambda: agent._accumulate_usage(first_executor),
        RelentlessAgent._usage_ledger_object.__code__,
        "return",
    )
    try:
        _run_concurrently([lambda: agent._accumulate_usage(second_executor)])
        after_second = agent.usage_snapshot()
        assert after_second == (3.25, 120, 5), after_second
        assert len(_session_records(agent, second_executor)) == 1
    finally:
        _release(first, resume, errors)
    assert agent.usage_snapshot() == (4.25, 130, 6), (
        f"a completed session bank was erased: {agent.usage_snapshot()}"
    )
    assert len(_session_records(agent, first_executor)) == 1
    assert len(_session_records(agent, second_executor)) == 1


def _finish_response(request: dict[str, Any]) -> dict[str, Any]:
    """Answer every model call with a ``finish`` costing 10 + 5 tokens."""
    arguments = {"success": True, "is_continue": False, "summary_in_html": "<p>done</p>"}
    return _tool_call_response("finish", json.dumps(arguments), *_CHEAP)


def test_sorcar_run_finally_folds_classifier_after_interrupted_bank(
    tmp_path: Path,
) -> None:
    """``SorcarAgent.run``'s mandatory ``finally`` always terminates.

    The round-2 deadlock: one injected stop leaked the usage lock
    inside a bank, and the next run's unwind — ``SorcarAgent.run``'s
    unconditional ``finally`` -> ``_fold_classifier_usage()`` — blocked
    forever.  The ledger fold is one lock-free append, so nothing can
    block.  This drives a REAL ``SorcarAgent.run`` (local HTTP model
    server, one session, one ``finish`` tool call) on an agent that
    survived a real injected stop inside a real bank, and asserts the
    whole run — reset, session bank, classifier fold — terminates with
    the classifier spend folded exactly once.
    """
    agent = _agent_after_one_interrupted_bank(lambda: SorcarAgent("stopped-parent"))
    assert isinstance(agent, SorcarAgent)
    # Preseed the classification state exactly as a prior classifier
    # run leaves it: verdict cached (no classifier model call inside
    # run) with unbanked classifier spend awaiting the finally's fold.
    agent._classification_attempted = True
    agent._classifier_spend = _ClassifierSpend(
        "classifier:preseeded-run", 0.25, 25, 2,
    )
    server = StandInModelServer(_finish_response)
    outcome: dict[str, object] = {}

    def drive() -> None:
        try:
            outcome["result"] = agent.run(
                model_name="gpt-4o-mini",
                prompt_template="Finish immediately.",
                max_steps=3,
                max_budget=1.0,
                max_sub_sessions=2,
                work_dir=str(tmp_path / "wd"),
                web_tools=False,
                is_parallel=False,
                append_basic_tools=False,
                verbose=False,
                model_config=server.model_config,
            )
        except BaseException as exc:  # noqa: BLE001 — re-raised below
            outcome["error"] = exc

    runner = threading.Thread(target=drive, daemon=True)
    try:
        runner.start()
        runner.join(timeout=120)
    finally:
        server.stop()
    assert not runner.is_alive(), (
        "SorcarAgent.run hung: its finally never finished folding "
        "the classifier spend"
    )
    error = outcome.get("error")
    if isinstance(error, BaseException):
        raise error
    payload = yaml.safe_load(str(outcome["result"]))
    assert payload["success"] is True
    budget, tokens, steps = agent.usage_snapshot()
    # The session banked the executor's spend (10 prompt + 5 completion
    # tokens, 1 step) and the finally folded the classifier's exactly
    # once on top.
    assert tokens == 15 + 25
    assert steps == 1 + 2
    assert budget >= 0.25
    assert agent._classifier_spend is None


def test_reset_lands_wholly_before_or_after_attribution(tmp_path: Path) -> None:
    """A reset crossing a live attribution never yields a mixed state.

    The attribution thread is paused BEFORE it loads the ledger; the
    real ``_reset`` then swaps in the new epoch.  The reset must be
    coherently all-zero, and the resumed attribution must land its
    whole triple in the NEW epoch — never a mix.
    """
    agent = SorcarAgent("reused-parent")
    agent._attribute_usage(5.0, 500, 15)
    worker, resume, errors = _start_paused(
        lambda: _attribute_sub_usage(agent, 8.0, 800, 24),
        RelentlessAgent._attribute_usage.__code__,
        "call",
    )
    try:
        # The next run's real reset, racing the paused attribution.
        agent._reset(
            model_name="m",
            max_sub_sessions=1,
            max_steps=1,
            max_budget=100.0,
            work_dir=str(tmp_path / "work"),
            docker_image=None,
        )
        assert agent.usage_snapshot() == (0.0, 0, 0), (
            f"reset published a mixed state: {agent.usage_snapshot()}"
        )
    finally:
        _release(worker, resume, errors)
    assert agent.usage_snapshot() == (8.0, 800, 24), (
        f"attribution crossing the reset tore: {agent.usage_snapshot()}"
    )


def test_attribution_holding_old_epoch_is_discarded_by_reset() -> None:
    """An attribution that loaded the pre-reset ledger linearizes before it.

    The other legal serialization of a reset/attribution race: the
    attribution already holds the OLD list reference when the reset
    swaps epochs, so its record lands in the discarded epoch — the
    observable history is attribution-then-reset, coherently zero.  A
    mixed state (some dimensions surviving the reset) must never occur.
    """
    agent = RelentlessAgent("reset-epoch")
    agent._attribute_usage(5.0, 500, 15)
    old_ledger = agent._usage_ledger.records
    worker, resume, errors = _start_paused(
        lambda: agent._attribute_usage(8.0, 800, 24),
        RelentlessAgent._usage_ledger_object.__code__,
        "return",
    )
    try:
        agent.reset_usage()
        assert agent.usage_snapshot() == (0.0, 0, 0)
    finally:
        _release(worker, resume, errors)
    assert agent.usage_snapshot() == (0.0, 0, 0), (
        f"a pre-reset attribution leaked into the new epoch: "
        f"{agent.usage_snapshot()}"
    )
    # The whole triple landed in the discarded epoch — not torn.
    assert any(
        (event.budget, event.tokens, event.steps) == (8.0, 800, 24)
        for event in old_ledger
    )


def test_concurrent_banks_and_attributions_thrash_exactly() -> None:
    """Interleaved banks and attributions on one agent sum exactly.

    Concurrent appenders must never lose either side's increment; with
    an append-only ledger every commit is preserved by construction.
    """
    agent = RelentlessAgent("t")
    executors = [
        _executor_with_spend(f"s{i}", 1.0, 100, 3) for i in range(4)
    ]
    _run_concurrently(
        [partial(agent._accumulate_usage, e) for e in executors]
        + [partial(_attribute_sub_usage, agent, 0.5, 50, 1) for _ in range(4)]
    )
    assert agent.usage_snapshot() == (6.0, 600, 16)


def test_double_bank_of_same_executor_counts_once() -> None:
    """The except-BaseException re-bank of a session must be a no-op."""
    agent = RelentlessAgent("t")
    executor = _executor_with_spend("s0", 1.25, 100, 3)
    # First bank: the success path of the session try block.
    agent._accumulate_usage(executor)
    # Second bank: what the ``except BaseException`` handler does after
    # a stop-injected KeyboardInterrupt unwound the first call.
    agent._accumulate_usage(executor)
    assert agent.usage_snapshot() == (1.25, 100, 3)
    assert len(_session_records(agent, executor)) == 1


def test_distinct_executors_still_accumulate() -> None:
    """Idempotency is per session; separate sessions all bank."""
    agent = RelentlessAgent("t")
    agent._accumulate_usage(_executor_with_spend("s0", 1.0, 10, 1))
    agent._accumulate_usage(_executor_with_spend("s1", 2.0, 20, 2))
    assert agent.usage_snapshot() == (3.0, 30, 3)


def test_concurrent_double_bank_races_count_once() -> None:
    """Racing bank attempts for ONE executor never double-count.

    Server threads read usage while the agent thread ends a session; racing bankers can
    each append a record, but they share one retry-stable session key,
    so readers count the session once.
    """
    agent = RelentlessAgent("t")
    executor = _executor_with_spend("s0", 0.5, 50, 5)
    _run_concurrently([lambda: agent._accumulate_usage(executor) for _ in range(8)])
    assert agent.usage_snapshot() == (0.5, 50, 5)


def test_zero_delta_attribution_appends_nothing() -> None:
    """A zero delta (an empty classifier fold) grows no ledger."""
    agent = RelentlessAgent("t")
    agent._attribute_usage(1.0, 10, 1)
    before = len(agent._usage_ledger.records)
    agent._attribute_usage(0.0, 0, 0)
    assert len(agent._usage_ledger.records) == before
    assert agent.usage_snapshot() == (1.0, 10, 1)


def test_duplicate_ledger_records_count_once() -> None:
    """Read-side dedup makes a duplicate session record a no-op.

    Exactly-once banking does NOT depend on the pre-append scan in
    ``_accumulate_usage`` (two racers can both pass it): duplicates of
    one session share the retry-stable key and the FIRST record wins on
    read.  This pins the read-side guarantee deterministically.
    """
    agent = RelentlessAgent("t")
    executor = _executor_with_spend("s0", 1.25, 100, 3)
    agent._accumulate_usage(executor)
    key = executor.__dict__["_usage_session_key"]
    # Exactly the record a fast-path-bypassing racer would append.
    agent._usage_ledger.records.append(_UsageEvent(key, 1.25, 100, 3))
    assert agent.usage_snapshot() == (1.25, 100, 3)
    assert len(_session_records(agent, executor)) == 2


def test_property_setters_overwrite_coherently() -> None:
    """Absolute counter overwrites derive exact deltas from the ledger."""
    agent = RelentlessAgent("t")
    agent._attribute_usage(1.5, 110, 4)
    agent.budget_used = 5.0
    agent.total_tokens_used = 7
    agent.total_steps = 2
    assert agent.usage_snapshot() == (5.0, 7, 2)
    before = len(agent._usage_ledger.records)
    # Overwriting with the current value appends nothing.
    agent.budget_used = 5.0
    agent.total_tokens_used = 7
    agent.total_steps = 2
    assert len(agent._usage_ledger.records) == before
    assert agent.usage_snapshot() == (5.0, 7, 2)


def test_reset_clears_banked_marks(tmp_path: Path) -> None:
    """A fresh run must bank fresh executors even after many banks."""
    agent = RelentlessAgent("t")
    executor = _executor_with_spend("s0", 1.0, 10, 1)
    agent._accumulate_usage(executor)
    agent._reset(
        model_name="m", max_sub_sessions=1, max_steps=1,
        max_budget=1.0, work_dir=str(tmp_path / "w"), docker_image=None,
    )
    assert agent.usage_snapshot() == (0.0, 0, 0)
    # After _reset the new epoch has no record for the SAME executor,
    # so a (hypothetically reused) session banks again into zero.
    agent._accumulate_usage(executor)
    assert agent.usage_snapshot() == (1.0, 10, 1)


class _RecordingPrinter(Printer):
    """Real Printer subclass that records every ``print`` call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def print(self, content: Any, type: str = "text", **kwargs: Any) -> None:
        """Record the call; the merged-result kwargs are asserted on."""
        self.calls.append((type, dict(kwargs)))

    def token_callback(self, token: str) -> None:
        """Unused by the merged-result emit path."""

    def reset(self) -> None:
        """Unused by the merged-result emit path."""


def test_emit_merged_result_event_coherent_under_banking_storm() -> None:
    """The merged-result emit reads one coherent triple mid-storm.

    Round-3 finding 2: ``_emit_merged_result_event`` read
    ``total_steps``, ``total_tokens_used`` and ``budget_used``
    separately, so a bank landing between two of the reads produced an
    impossible mix in the emitted Result event.  Every banked unit here
    is (1.0, 100, 3), so any coherent read satisfies
    ``tokens == 100*k``, ``cost == k`` and ``steps == 3*k`` for one k;
    a torn read breaks the proportion.  Before every emission the test
    waits for at least one more bank, so each emission must report a
    strictly larger coherent total than the one before.
    """
    agent = RelentlessAgent("emitter")
    printer = _RecordingPrinter()
    agent.printer = printer  # type: ignore[assignment]
    stop = threading.Event()
    errors: list[BaseException] = []

    def storm(banker: int) -> None:
        i = 0
        try:
            while not stop.is_set():
                agent._accumulate_usage(
                    _executor_with_spend(f"storm-{banker}-{i}", 1.0, 100, 3)
                )
                i += 1
        except BaseException as exc:  # noqa: BLE001 — asserted below
            errors.append(exc)

    bankers = [
        threading.Thread(target=storm, args=(b,), daemon=True) for b in range(4)
    ]
    try:
        for banker in bankers:
            banker.start()
        for _ in range(50):
            banked = len(agent._usage_ledger_object().records)
            deadline = time.monotonic() + _WAIT
            while len(agent._usage_ledger_object().records) <= banked:
                assert time.monotonic() < deadline, "the banking storm stalled"
                time.sleep(0.0005)
            agent._emit_merged_result_event(
                {"success": True, "is_continue": False, "summary": "s"}
            )
    finally:
        stop.set()
        for banker in bankers:
            if banker.ident is not None:
                banker.join(timeout=_WAIT)
    assert not any(b.is_alive() for b in bankers) and errors == [], errors

    assert len(printer.calls) == 50
    previous_k = 0
    for type_, kwargs in printer.calls:
        assert type_ == "result"
        tokens = kwargs["total_tokens"]
        steps = kwargs["step_count"]
        cost = float(str(kwargs["cost"]).lstrip("$"))
        assert tokens % 100 == 0, (tokens, cost, steps)
        k = tokens // 100
        assert steps == 3 * k, (tokens, cost, steps)
        assert abs(cost - float(k)) < 1e-9, (tokens, cost, steps)
        assert k > previous_k, ("an emission missed the bank before it", k, previous_k)
        previous_k = k
