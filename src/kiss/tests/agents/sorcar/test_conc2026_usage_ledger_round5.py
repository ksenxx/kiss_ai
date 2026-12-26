# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E regressions for the round-5 usage-ledger hardening.

The round-4 review (``tmp/review4-usage.md``) demonstrated five
defects; the ones whose code survives are regression-tested here
(finding 1's KISSAgent source atomicity lives in
``kiss/tests/core/test_conc2026_kiss_agent_usage_atomicity.py``;
findings 2a and 3 covered the in-process fan-out engine's abandoned-child
reclaim, which is gone with the engine: ``run_parallel`` children are
daemon sub-tasks now):

* Finding 2b — the mandatory classifier fold had one unkeyed append
  and no safe retry: a stop before it lost the spend, a blind retry
  after it would double-count.  The fold now appends under the
  classification's stable transaction key BEFORE clearing the consumed
  markers.
* Finding 4 — ledger reads were O(records ever appended) and repeated
  adjustments were quadratic (20,000 took 25s).  Bounded compaction
  folds the deduped prefix into a base record; reads stay
  O(threshold) and dedup keys stay counted forever.
* Finding 5 — ``_emit_merged_result_event`` zeroed the printer offsets
  before entering its restoration ``try``, so a stop in the gap left
  them zeroed.  The ``try`` now begins before the first mutation.

All tests drive the real classes with real threads and real injected
``KeyboardInterrupt``s at every opcode boundary of the real commit
paths.  No mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

import sys
import threading
import time
import types
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from kiss.agents.sorcar.relentless_agent import (
    _COMPACTION_THRESHOLD,
    RelentlessAgent,
    _UsageEvent,
)
from kiss.agents.sorcar.sorcar_agent import (
    SorcarAgent,
    _attribute_sub_usage,
    _ClassifierSpend,
)
from kiss.core.kiss_agent import KISSAgent
from kiss.core.printer import Printer
from kiss.tests.agents.sorcar.test_conc2026_usage_ledger_round7 import _line_of

_WAIT = 30.0


def _executor_with_spend(
    name: str, budget: float, tokens: int, steps: int,
) -> KISSAgent:
    """Return a real KISSAgent carrying the given accrued counters."""
    executor = KISSAgent(name)
    executor.budget_used = budget
    executor.total_tokens_used = tokens
    executor.step_count = steps
    return executor


def _codes_with_nested(functions: list[Any]) -> frozenset[types.CodeType]:
    """Code objects of *functions* plus their nested comprehensions."""
    stack: list[types.CodeType] = [fn.__code__ for fn in functions]
    codes: set[types.CodeType] = set()
    while stack:
        code = stack.pop()
        codes.add(code)
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                stack.append(const)
    return frozenset(codes)


def _run_with_injection_at(
    operation: Callable[[], object],
    codes: frozenset[types.CodeType],
    boundary: int,
    visited: set[types.CodeType] | None = None,
) -> tuple[bool, bool]:
    """Run *operation*, raising one KeyboardInterrupt at an opcode boundary.

    ``sys.settrace`` with opcode events is the exact delivery model of
    ``PyThreadState_SetAsyncExc`` (the server's stop watchdog): the
    exception is raised between two bytecodes of the traced path.
    When given, *visited* collects every code object of *codes* the
    run entered, so a sweep can prove it reached its targets.

    Returns:
        ``(injected, interrupted)`` — ``injected`` is False when the
        path had fewer opcode events than *boundary*.
    """
    seen = 0
    injected = False

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        nonlocal seen, injected
        if frame.f_code in codes:
            if visited is not None:
                visited.add(frame.f_code)
            frame.f_trace_opcodes = True
            if event == "opcode" and not injected:
                if seen == boundary:
                    injected = True
                    raise KeyboardInterrupt("injected stop")
                seen += 1
        return tracer

    interrupted = False
    previous = sys.gettrace()
    try:
        sys.settrace(tracer)
        operation()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        sys.settrace(previous)
    return injected, interrupted


def _run_paused_at(
    operation: Callable[[], object],
    code: types.CodeType,
    event_kind: str,
    line: int | None,
    paused: threading.Event,
    resume: threading.Event,
    errors: list[BaseException],
) -> None:
    """Run *operation*, pausing once at *event_kind* of *code*.

    The pause models any admitted scheduling delay (GIL preemption, a
    debugger, an OS stall) at an exact execution point; ``sys.settrace``
    is thread-local, so only the calling thread is delayed.  A *line*
    narrows a ``"line"`` pause to that source line.  The thread's
    previous trace hook is restored afterwards, and the operation's
    exception (or an expired resume) is recorded in *errors*.
    """
    stopped = False
    previous = sys.gettrace()

    def trace(frame: Any, event: str, arg: Any) -> Any:
        nonlocal stopped
        if (
            frame.f_code is code
            and event == event_kind
            and (line is None or frame.f_lineno == line)
            and not stopped
        ):
            stopped = True
            paused.set()
            assert resume.wait(timeout=_WAIT), "the paused worker was never resumed"
        return trace

    sys.settrace(trace)
    try:
        operation()
    except BaseException as exc:  # noqa: BLE001 — asserted by _release
        errors.append(exc)
    finally:
        sys.settrace(previous)


def _start_paused(
    operation: Callable[[], object],
    code: types.CodeType,
    event_kind: str,
    line: int | None = None,
) -> tuple[threading.Thread, threading.Event, list[BaseException]]:
    """Start *operation* on a daemon thread and wait until it is paused.

    Returns:
        ``(worker, resume, errors)``: call :func:`_release` with them
        in a ``finally`` so a failing test never strands the worker.
    """
    paused = threading.Event()
    resume = threading.Event()
    errors: list[BaseException] = []
    worker = threading.Thread(
        target=_run_paused_at,
        args=(operation, code, event_kind, line, paused, resume, errors),
        daemon=True,
    )
    worker.start()
    if not paused.wait(timeout=_WAIT):
        _release(worker, resume, errors)
        raise AssertionError("the worker never reached its pause point")
    return worker, resume, errors


def _release(
    worker: threading.Thread,
    resume: threading.Event,
    errors: list[BaseException],
) -> None:
    """Resume a worker of :func:`_start_paused` and require a clean finish."""
    resume.set()
    worker.join(timeout=_WAIT)
    assert not worker.is_alive(), "the resumed worker hung"
    assert errors == [], f"the paused operation failed: {errors}"


# ---------------------------------------------------------------------------
# Finding 2b — the classifier fold is keyed and retry-safe.
# ---------------------------------------------------------------------------

#: The in-memory fold path.  ``_file_classifier_charges`` is left out:
#: with no persisted task row (as here) it returns before filing, so
#: sweeping it would claim coverage of filing that never runs.
_FOLD_FUNCTIONS = [
    SorcarAgent._fold_classifier_usage,
    SorcarAgent._bank_classifier_spend,
    RelentlessAgent._attribute_usage,
    RelentlessAgent._commit_usage_event,
    _UsageEvent.__new__,
]
_FOLD_CODES = _codes_with_nested(_FOLD_FUNCTIONS)


def _unvisited(functions: list[Any], visited: set[types.CodeType]) -> list[str]:
    """Names of *functions* whose code a sweep never entered."""
    return [fn.__qualname__ for fn in functions if fn.__code__ not in visited]


def test_classifier_fold_interrupted_at_every_boundary_folds_exactly_once() -> None:
    """One injected stop at ANY fold opcode: the retry folds exactly once.

    Round-4 finding 2b, rewritten from
    ``tmp/review-scratch4/repro_classifier_fold_interrupt.py`` to
    assert FIXED behavior: whether the stop lands before the keyed
    append (the old design lost the spend — the transient fields were
    later cleared without a fold) or after it but before the consumed
    markers clear (a blind retry used to double-count), retrying the
    fold converges to the classifier spend banked EXACTLY once and the
    transient fields cleared.
    """
    spend = (0.25, 25, 2)
    boundary = 0
    visited: set[types.CodeType] = set()
    while True:
        agent = SorcarAgent("classifier-fold")
        agent._classifier_spend = _ClassifierSpend(
            "classifier:test-invocation", *spend,
        )
        injected, interrupted = _run_with_injection_at(
            agent._fold_classifier_usage, _FOLD_CODES, boundary, visited,
        )
        if not injected:
            break
        assert interrupted, f"boundary {boundary}: injection was swallowed"
        # The retry: the next fold on any unwind path.
        agent._fold_classifier_usage()
        assert agent.usage_snapshot() == spend, (
            f"boundary {boundary}: classifier spend lost or double-counted: "
            f"{agent.usage_snapshot()}"
        )
        assert agent._classifier_spend is None
        boundary += 1
    assert boundary > 0
    assert _unvisited(_FOLD_FUNCTIONS, visited) == []


def test_classifier_fold_is_idempotent() -> None:
    """Folding twice banks the published classifier spend exactly once."""
    agent = SorcarAgent("idempotent-fold")
    agent._classifier_spend = _ClassifierSpend("classifier:x", 0.25, 25, 2)
    agent._fold_classifier_usage()
    agent._fold_classifier_usage()
    assert agent.usage_snapshot() == (0.25, 25, 2)
    assert agent._classifier_spend is None


# ---------------------------------------------------------------------------
# Finding 4 — bounded compaction: exact totals, bounded reads, kept dedup.
# ---------------------------------------------------------------------------


class _OffsetPrinter(Printer):
    """Real Printer subclass carrying the per-task usage offsets."""

    def __init__(self) -> None:
        self.tokens_offset = 0
        self.budget_offset = 0.0
        self.steps_offset = 0
        self.calls: list[dict[str, Any]] = []

    def print(self, content: Any, type: str = "text", **kwargs: Any) -> None:
        """Record the call; offset/emit tests assert on the kwargs."""
        self.calls.append(dict(kwargs))

    def token_callback(self, token: str) -> None:
        """Unused by these paths."""

    def reset(self) -> None:
        """Unused by these paths."""


def test_compaction_preserves_session_and_transaction_dedup() -> None:
    """Keys folded into the base stay counted: no re-bank ever double-counts."""
    agent = RelentlessAgent("compact-dedup")
    executor = _executor_with_spend("s0", 1.25, 100, 3)
    agent._accumulate_usage(executor)
    agent._attribute_usage(1.0, 10, 1, key="reclaim:child:0")
    expected = (1.25 + 1.0, 110, 4)
    assert agent.usage_snapshot() == expected
    # Force several compactions over the banked keys.
    for _ in range(_COMPACTION_THRESHOLD * 3):
        agent._attribute_usage(0.5, 100, 1)
    grown = (
        expected[0] + _COMPACTION_THRESHOLD * 3 * 0.5,
        expected[1] + _COMPACTION_THRESHOLD * 3 * 100,
        expected[2] + _COMPACTION_THRESHOLD * 3,
    )
    assert agent.usage_snapshot() == grown
    # Retries of both keyed transactions must dedup against the base.
    agent._accumulate_usage(executor)
    agent._attribute_usage(1.0, 10, 1, key="reclaim:child:0")
    assert agent.usage_snapshot() == grown, (
        "a key folded into the compaction base was re-counted"
    )


def test_repeated_attributions_are_not_quadratic() -> None:
    """20,000 offset-refreshing attributions finish fast with bounded reads.

    The round-4 benchmark measured 25.4 seconds for 20,000 repeated
    ``_attribute_sub_usage`` calls (each appends one record and re-sums
    the WHOLE ledger to refresh the printer offsets): 1 + 2 + ... + n
    record visits.  With compaction every read is O(threshold), so the
    same workload is linear: eight times the writes must cost well
    under 24 times this thread's CPU time (quadratic reads cost 64
    times).  A ratio, not an absolute ceiling, so a tracer, a slow host
    or other threads' load slows both runs alike; the bounded
    live-record assertion pins the read size directly.
    """
    small = _attribution_cpu_seconds(2_500)
    large = _attribution_cpu_seconds(20_000)
    assert large < 24 * small, (
        f"8x the attributions took {large / small:.1f}x the CPU time "
        "— quadratic ledger reads"
    )


def _attribution_cpu_seconds(writes: int) -> float:
    """Return this thread's CPU time for *writes* exact attributions."""
    agent = SorcarAgent("linear-attributions")
    agent.printer = _OffsetPrinter()  # type: ignore[assignment]
    started = time.thread_time()
    for _ in range(writes):
        _attribute_sub_usage(agent, 0.5, 100, 1)
    elapsed = time.thread_time() - started
    assert agent.usage_snapshot() == (writes * 0.5, writes * 100, writes)
    ledger = agent._usage_ledger_object()
    assert len(ledger.records) - ledger.view.fold_index < _COMPACTION_THRESHOLD
    printer = agent.printer
    assert isinstance(printer, _OffsetPrinter)
    assert printer.budget_offset == writes * 0.5
    assert printer.tokens_offset == writes * 100
    assert printer.steps_offset == writes
    return elapsed


def test_concurrent_writers_and_readers_stay_exact_across_compaction() -> None:
    """Racing writers, readers and compactions never lose or tear a record."""
    agent = RelentlessAgent("compact-storm")
    writers = 4
    per_writer = _COMPACTION_THRESHOLD * 4
    total = writers * per_writer
    barrier = threading.Barrier(writers + 2, timeout=_WAIT)
    stop_reading = threading.Event()
    # Every writer parks halfway (several compactions in) until a reader
    # has read that half-written ledger, so the readers provably check
    # compacted, nonzero states and not just the empty or final ledger.
    midway_read = threading.Event()
    errors: list[object] = []

    def write() -> None:
        try:
            barrier.wait()
            for i in range(per_writer):
                if i == per_writer // 2:
                    assert midway_read.wait(_WAIT), "no reader saw the midway ledger"
                agent._attribute_usage(0.5, 100, 1)
        except BaseException as exc:  # noqa: BLE001 — asserted below
            errors.append(exc)

    def read() -> None:
        try:
            barrier.wait()
            while not stop_reading.is_set():
                budget, tokens, steps = agent.usage_snapshot()
                if tokens != steps * 100 or budget != steps * 0.5:
                    errors.append((budget, tokens, steps))
                    return
                if total // 2 <= steps < total:
                    midway_read.set()
        except BaseException as exc:  # noqa: BLE001 — asserted below
            errors.append(exc)

    threads = [threading.Thread(target=write, daemon=True) for _ in range(writers)] + [
        threading.Thread(target=read, daemon=True) for _ in range(2)
    ]
    try:
        for t in threads:
            t.start()
        for t in threads[:writers]:
            t.join(timeout=_WAIT)
            assert not t.is_alive()
    finally:
        barrier.abort()
        stop_reading.set()
        for t in threads:
            if t.ident is not None:
                t.join(timeout=_WAIT)
    assert not any(t.is_alive() for t in threads)
    assert errors == [], f"a worker failed or a reader saw a torn snapshot: {errors}"
    assert midway_read.is_set()
    assert agent.usage_snapshot() == (total * 0.5, total * 100, total), (
        "compaction lost or double-counted records under concurrency"
    )


def test_reset_during_storm_lands_wholly_before_or_after() -> None:
    """A reset during an old-epoch compaction leaves only the new epoch.

    An old-epoch writer is parked inside ``_maybe_compact`` just before
    it publishes its folded view; the reset swaps epochs while it is
    parked and new-epoch records commit.  Once the old compaction
    finishes, the new epoch must hold exactly its own records with no
    old residue, and the old fold must land in the discarded epoch.
    """
    agent = RelentlessAgent("compact-reset")
    agent._attribute_usage(3.0, 7, 1)
    old_ledger = agent._usage_ledger_object()
    publish = _line_of(RelentlessAgent._maybe_compact, "ledger.view = _LedgerView(")

    def fill_old_epoch() -> None:
        for _ in range(_COMPACTION_THRESHOLD - 1):
            agent._attribute_usage(0.5, 100, 1)

    worker, resume, errors = _start_paused(
        fill_old_epoch, RelentlessAgent._maybe_compact.__code__, "line", publish,
    )
    try:
        assert old_ledger.view.fold_index == 0
        agent.reset_usage()
        for _ in range(3):
            agent._attribute_usage(0.25, 10, 1)
    finally:
        _release(worker, resume, errors)
    assert agent._usage_ledger_object() is not old_ledger
    assert agent.usage_snapshot() == (0.75, 30, 3), (
        f"old epoch leaked into the reset ledger: {agent.usage_snapshot()}"
    )
    assert old_ledger.view.fold_index == _COMPACTION_THRESHOLD
    assert len(old_ledger.records) == _COMPACTION_THRESHOLD


def test_commit_racing_a_compaction_counts_exactly_once_at_every_boundary() -> None:
    """A whole compaction at ANY commit opcode never loses or doubles a record.

    The writer thread is parked at every opcode boundary of the real
    commit path in turn; while it is parked, the main thread runs a
    COMPLETE compaction (fold plus the single view publication).  The
    parked commit then resumes — its append landed either before the
    fold snapshot (already folded) or after it (still in the unfolded
    suffix) — and in every interleaving the totals must show the
    pre-filled records plus the racing event EXACTLY once.  This pins
    the append-is-the-commit invariant deterministically (the storm
    test only samples interleavings).
    """
    prefill = 10
    expected = (prefill * 0.5 + 1.0, prefill * 100 + 10, prefill + 1)
    codes = _codes_with_nested(
        [RelentlessAgent._commit_usage_event, _UsageEvent.__new__]
    )
    boundary = 0
    while True:
        agent = RelentlessAgent("commit-vs-compaction")
        for _ in range(prefill):
            agent._attribute_usage(0.5, 100, 1)
        ledger = agent._usage_ledger_object()
        paused = threading.Event()
        resume = threading.Event()
        state = {"seen": 0, "paused_here": False}
        errors: list[BaseException] = []

        def writer(
            b: int = boundary,
            state: dict[str, Any] = state,
            errors: list[BaseException] = errors,
        ) -> None:
            def tracer(frame: Any, event: str, arg: Any) -> Any:
                if frame.f_code in codes:
                    frame.f_trace_opcodes = True
                    if event == "opcode" and not state["paused_here"]:
                        if state["seen"] == b:
                            state["paused_here"] = True
                            paused.set()
                            assert resume.wait(timeout=_WAIT)
                        else:
                            state["seen"] += 1
                return tracer

            sys.settrace(tracer)
            try:
                agent._attribute_usage(1.0, 10, 1, key="racing-txn")
            except BaseException as exc:  # noqa: BLE001 — asserted below
                errors.append(exc)
            finally:
                sys.settrace(None)

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + _WAIT
            while not paused.wait(timeout=0.01) and thread.is_alive():
                assert time.monotonic() < deadline, "writer neither paused nor ended"
            if paused.is_set():
                agent._maybe_compact(ledger)
        finally:
            resume.set()
            thread.join(timeout=_WAIT)
        assert not thread.is_alive() and errors == [], (boundary, errors)
        # The terminal (unpaused) iteration must be exact too.
        assert agent.usage_snapshot() == expected, (
            f"boundary {boundary}: compaction racing the commit lost or "
            f"doubled the record: {agent.usage_snapshot()}"
        )
        if not state["paused_here"]:
            break
        boundary += 1
    assert boundary > 0


def test_compaction_skips_when_another_compaction_is_running() -> None:
    """The non-blocking claim makes a losing compactor a silent no-op."""
    agent = RelentlessAgent("compaction-claim")
    for _ in range(5):
        agent._attribute_usage(0.5, 100, 1)
    ledger = agent._usage_ledger_object()
    before = len(ledger.records)
    # The loser runs on a worker so that a blocking claim (the regression)
    # fails on the deadline instead of deadlocking this thread on its
    # own lock; releasing the lock frees the worker either way.
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert ledger.compaction_lock.acquire(blocking=False)
        try:
            pool.submit(agent._maybe_compact, ledger).result(timeout=_WAIT)
            # No fold happened: the records are untouched and the view is
            # still the empty one.
            assert len(ledger.records) == before
            assert ledger.view.fold_index == 0
        finally:
            ledger.compaction_lock.release()
    assert agent.usage_snapshot() == (2.5, 500, 5)


def test_keyless_records_fold_exactly_once() -> None:
    """A keyless one-shot record folds once and is never re-counted."""
    agent = RelentlessAgent("keyless")
    ledger = agent._usage_ledger_object()
    agent._attribute_usage(1.0, 10, 1)
    agent._attribute_usage(0.5, 100, 1, key="reclaim:x")
    agent._maybe_compact(ledger)
    agent._maybe_compact(ledger)
    assert agent.usage_snapshot() == (1.5, 110, 2)
    # Compaction never touches the append-only records list; the whole
    # prefix is covered by the published view, and one-shot records
    # leave no residue in the folded sources.
    assert ledger.view.fold_index == len(ledger.records)
    assert ledger.view.seen.levels == ({"reclaim:x"},)


# ---------------------------------------------------------------------------
# Finding 5 — merged-result offsets survive a stop at every boundary.
# ---------------------------------------------------------------------------

_EMIT_FUNCTIONS = [
    RelentlessAgent._emit_merged_result_event,
    RelentlessAgent._print_merged_result,
    RelentlessAgent._usage_net_of_printer_offsets,
]
_EMIT_CODES = _codes_with_nested(_EMIT_FUNCTIONS)


def test_emit_merged_result_never_mutates_offsets_at_any_boundary() -> None:
    """One injected stop at ANY emit opcode leaves the offsets untouched.

    Round-4 finding 5, rewritten from
    ``tmp/review-scratch4/repro_emit_offset_interrupt.py`` to assert
    FIXED behavior: the emit no longer zeroes/restores the printer's
    task-keyed offsets at all — it passes offset-adjusted raw values,
    which the printer re-offsets — so NO injection point (including one
    landing inside what used to be the restoration loop) can leave the
    offsets mutated.  When the print itself completed before the
    injection, its raw totals must equal the cumulative snapshot minus
    the untouched offsets.
    """
    offsets = (200, 2.0, 6)
    cumulative = (2.5, 450, 8)
    boundary = 0
    visited: set[types.CodeType] = set()
    while True:
        agent = RelentlessAgent("emit-interrupt")
        printer = _OffsetPrinter()
        printer.tokens_offset, printer.budget_offset, printer.steps_offset = (
            offsets
        )
        agent.printer = printer  # type: ignore[assignment]
        agent._attribute_usage(*cumulative)
        injected, _interrupted = _run_with_injection_at(
            lambda: agent._emit_merged_result_event(
                {"success": True, "is_continue": False, "summary": "done"}
            ),
            _EMIT_CODES,
            boundary,
            visited,
        )
        current = (
            printer.tokens_offset,
            printer.budget_offset,
            printer.steps_offset,
        )
        assert current == offsets, (
            f"boundary {boundary}: the injected stop left the printer "
            f"offsets mutated: {current}"
        )
        for kwargs in printer.calls:
            assert kwargs["total_tokens"] == cumulative[1] - offsets[0]
            assert kwargs["step_count"] == cumulative[2] - offsets[2]
            assert kwargs["cost"] == f"${cumulative[0] - offsets[1]:.4f}"
        if not injected:
            assert len(printer.calls) == 1
            break
        boundary += 1
    assert boundary > 0
    assert _unvisited(_EMIT_FUNCTIONS, visited) == []
