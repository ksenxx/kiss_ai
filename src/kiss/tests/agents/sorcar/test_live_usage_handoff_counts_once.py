# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A session being banked is counted exactly once by live usage readers.

``RelentlessAgent.perform_task`` banks a finished session into the
ledger BEFORE dropping it from ``_current_executor``.  A server-thread
reader that sums "banked + live" between those two statements used to
see the session twice; ``live_usage_snapshot`` (reached through
``_live_agent_usage``) decides from the same ledger prefix it summed
whether the live session is already in it.

Real classes, real threads, no doubles: the reader thread polls while
the agent thread performs the handoff thousands of times.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from kiss.agents.sorcar.relentless_agent import RelentlessAgent, _session_usage
from kiss.agents.sorcar.sorcar_agent import _live_agent_usage
from kiss.core.kiss_agent import KISSAgent


def _spent_executor(name: str) -> KISSAgent:
    """Return a real KISSAgent that has spent $1 / 100 tokens / 3 steps."""
    executor = KISSAgent(name)
    executor.budget_used = 1.0
    executor.total_tokens_used = 100
    executor.step_count = 3
    return executor


def _read_until(
    stop: threading.Event, check: Callable[[], None], errors: list[BaseException],
) -> None:
    try:
        while not stop.is_set():
            check()
    except BaseException as exc:  # surfaced on the test's thread by ``_readers``
        errors.append(exc)


@contextmanager
def _readers(check: Callable[[], None]) -> Iterator[None]:
    """Run *check* in a loop on four threads while the block runs; stop and join them after."""
    stop = threading.Event()
    errors: list[BaseException] = []
    threads = [
        threading.Thread(target=_read_until, args=(stop, check, errors), daemon=True)
        for _ in range(4)
    ]
    try:
        for thread in threads:
            thread.start()
        yield
    finally:
        stop.set()
        for thread in threads:
            if thread.ident is not None:  # a failed start leaves the rest unstarted
                thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads), "a reader never stopped"
    if errors:
        raise errors[0]


def test_reader_never_sees_a_session_twice_during_the_handoff() -> None:
    """Every read during bank-then-clear is the banked total, or that plus one session."""
    agent = RelentlessAgent("handoff")
    sessions = 400
    started = [0]  # sessions the writer has begun; the spend is never above it
    writing = [True]
    overlapped: list[int] = []  # reads begun after the first session, before the last ended
    bad: list[tuple[float, int, int]] = []

    def read_once() -> None:
        low = started[0]
        budget, tokens, steps = _live_agent_usage(agent)
        high = started[0]
        if low and writing[0]:
            overlapped.append(low)
        # The spend is a whole number of $1/100/3 sessions: the banked
        # ones plus at most the live one, so between the sessions begun
        # before the read (less the one not yet live) and after it.  A
        # double count is one session above that.
        whole = round(budget)
        if (
            abs(budget - whole) > 1e-9
            or tokens != whole * 100
            or steps != whole * 3
            or not low - 1 <= whole <= high
        ):
            bad.append((budget, tokens, steps))

    with _readers(read_once):
        # At least *sessions* handoffs, and on until a read has overlapped them.
        while started[0] < sessions or not overlapped and started[0] < 100 * sessions:
            executor = _spent_executor(f"s{started[0]}")
            started[0] += 1
            agent._current_executor = executor
            # The handoff exactly as perform_task does it: bank, then clear.
            agent._accumulate_usage(executor)
            agent._current_executor = None
        writing[0] = False
    assert overlapped, "no read ran while the sessions were handed off"
    assert not bad, f"{len(bad)} reads double-counted a session, e.g. {bad[:3]}"
    done = started[0]
    assert _live_agent_usage(agent) == (float(done), done * 100, done * 3)


def _valid_epoch_total(budget: float, tokens: int, steps: int) -> bool:
    """Whether a triple is one whole epoch state of the reset test below.

    Epoch ``k`` (1-based) holds an attribution of ``$10k`` plus, while a
    session is current or banked, that epoch's session of ``$s`` where
    ``s`` alternates 1, 2, 1, ...; the moment between reset and
    attribution is 0.  A live session added to a ledger of another
    epoch yields ``10k + s`` with the WRONG parity, or ``s`` alone.
    """
    whole = round(budget)
    if abs(budget - whole) > 1e-9 or tokens != whole * 100 or steps != whole * 3:
        return False
    if whole == 0:
        return True
    k, s = divmod(whole, 10)
    return k >= 1 and s in (0, 1 + (k - 1) % 2)


def test_reader_never_mixes_epochs_across_a_reset() -> None:
    """A read overlapping bank, clear and ``reset_usage`` reports one epoch, never a mix.

    The writer banks the current session, clears it, resets the
    ledger, attributes the new epoch's amount and sets a new current
    session; readers must see a state of one epoch only (see
    :func:`_valid_epoch_total`), never a live session added to a
    ledger it never belonged to.
    """
    agent = RelentlessAgent("epochs")
    rounds = 300
    bad: list[tuple[float, int, int]] = []

    def read_once() -> None:
        triple = _live_agent_usage(agent)
        if not _valid_epoch_total(*triple):
            bad.append(triple)

    def session(epoch: int) -> KISSAgent:
        spend = 1 + (epoch - 1) % 2
        executor = KISSAgent(f"s{epoch}")
        executor.budget_used = float(spend)
        executor.total_tokens_used = 100 * spend
        executor.step_count = 3 * spend
        return executor

    with _readers(read_once):
        agent._attribute_usage(10.0, 1000, 30)
        current = session(1)
        agent._current_executor = current
        for epoch in range(2, rounds + 2):
            agent._accumulate_usage(current)
            agent._current_executor = None
            agent.reset_usage()
            agent._attribute_usage(10.0 * epoch, 1000 * epoch, 30 * epoch)
            current = session(epoch)
            agent._current_executor = current
    assert not bad, f"{len(bad)} reads mixed two epochs, e.g. {bad[:3]}"


def test_live_session_is_added_until_banked() -> None:
    """Before the bank the live session counts; after it, the ledger alone does."""
    agent = RelentlessAgent("live")
    executor = _spent_executor("s0")
    agent._current_executor = executor
    assert _live_agent_usage(agent) == (1.0, 100, 3)
    agent._accumulate_usage(executor)
    assert _live_agent_usage(agent) == (1.0, 100, 3), "banked but still current: once"
    agent._current_executor = None
    assert _live_agent_usage(agent) == (1.0, 100, 3)


def _read_paused_at_return_of(agent: RelentlessAgent, code: Any) -> tuple[Any, Any, list[Any]]:
    """Start a ``live_usage_snapshot`` thread that stops when *code* first returns.

    Returns the thread, the event set once it is parked and the event
    that lets it go on, and the list its result lands in.  The trace
    function runs on the reader thread only.
    """
    parked, go = threading.Event(), threading.Event()
    result: list[tuple[float, int, int] | None] = []

    def pause(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code is not code or parked.is_set():
            return None
        if event == "return":
            parked.set()
            if not go.wait(30):
                result.append(None)  # an expired pause fails the caller's equality check
        return pause

    def read() -> None:
        sys.settrace(pause)
        try:
            result.append(agent.live_usage_snapshot())
        finally:
            sys.settrace(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    assert parked.wait(30)
    return reader, go, result


def test_a_reset_during_the_read_starts_it_over() -> None:
    """A reset in the middle of a read never pairs a stale part with the new epoch.

    First the reader stops after the live read while the session
    spends more and the ledger is reset: the read must equal one made
    after the reset, not the new epoch plus the stale live triple.
    Then it stops after taking the ledger while the session is banked,
    dropped and the ledger reset: it must not return the discarded
    epoch's totals.
    """
    agent = RelentlessAgent("reset-mid-read")
    agent._attribute_usage(5.0, 50, 1)
    executor = _spent_executor("s0")
    agent._current_executor = executor
    reader, go, result = _read_paused_at_return_of(agent, _session_usage.__code__)
    try:
        executor.budget_used = 2.0
        agent.reset_usage()
    finally:
        go.set()
        reader.join(30)
    assert result == [(2.0, 100, 3)] == [agent.live_usage_snapshot()]

    code = RelentlessAgent._usage_ledger_object.__code__
    reader, go, result = _read_paused_at_return_of(agent, code)
    try:
        agent._accumulate_usage(executor)
        agent._current_executor = None
        agent.reset_usage()
    finally:
        go.set()
        reader.join(30)
    assert result == [(0.0, 0, 0)] == [agent.live_usage_snapshot()]
