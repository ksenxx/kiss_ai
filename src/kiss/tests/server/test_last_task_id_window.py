# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``_last_task_id`` must never be ``None`` mid-run.

``ChatSorcarAgent.run`` used to clear ``self._last_task_id = None`` on
entry and only re-publish it after ``_add_task``.  Between those two
statements sit a SQLite read (``build_chat_prompt``'s chat/task-chain
context load) and a SQLite write — a window of tens of milliseconds,
far longer under DB contention.  Server threads read the attribute
during that window (``commands._admit_steer`` and the printer's
broadcast fan-out), and all resolve ``None``: the user's queued
message is then stamped with no task id and mis-routed or dropped.
``_task_id_lock`` did not help, because only the writer ever took it.

The tests below use real threads and the real server-side readers.
The window is opened deterministically by a :class:`Pause` that holds
the second run's worker at the entry of the REAL ``build_chat_prompt``
— no sleeps, no patching of production code.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Iterator
from typing import Any, cast

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.sorcar_agent import _persisted_task_id
from kiss.server import agent_state
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
    history_rows,
    wait_for,
)
from kiss.tests.server.pause import Pause, on_thread


@pytest.fixture
def env() -> Iterator[IsolatedKissHome]:
    """An isolated KISS_HOME + history DB + scratch git repo."""
    isolated = IsolatedKissHome("kiss-f4-")
    try:
        yield isolated
    finally:
        isolated.cleanup()


def _run_task(
    env: IsolatedKissHome, agent: ChatSorcarAgent, server: StandInModelServer,
    prompt: str,
) -> str:
    """Run one real task through the stand-in model."""
    return agent.run(
        prompt_template=prompt,
        model_name=STANDIN_MODEL,
        model_config=server.model_config,
        work_dir=str(env.repo),
    )


def test_followup_run_never_exposes_a_none_task_id(
    env: IsolatedKissHome,
) -> None:
    """A second run must not blank the id its readers depend on.

    The server threads that resolve "which task is this tab running?"
    read the attribute directly.  While run #2 is still allocating its
    row, the previous run's id is stale but valid; ``None`` is not an
    answer any of those callers can use.  ``build_chat_prompt`` is the
    first of the two SQLite round-trips that make up the window, so
    holding run #2's worker at its entry reproduces the exact
    interleaving without altering what the code does.
    """
    server = StandInModelServer(lambda request: finish_response("f4 done"))
    agent = ChatSorcarAgent("f4-window")
    second: dict[str, Any] = {}

    def run_second() -> None:
        try:
            second["result"] = _run_task(env, agent, server, "SECOND TASK")
        except BaseException as exc:  # noqa: BLE001 — recorded below
            second["error"] = exc

    thread = threading.Thread(target=run_second, daemon=True)
    window = Pause(ChatSorcarAgent.build_chat_prompt.__code__, functools.partial(on_thread, thread))
    try:
        _run_task(env, agent, server, "FIRST TASK")
        first_task_id = agent._last_task_id
        assert isinstance(first_task_id, str) and first_task_id
        state = agent_state.AgentState("f4-state", agent=cast(Any, agent))
        with window:
            thread.start()
            assert window.paused.wait(30), "run #2 never reached the window"
            assert agent._last_task_id is not None, (
                "run #2 blanked _last_task_id while its history row was "
                "still being written; every server-thread reader now "
                "resolves None"
            )
            assert _persisted_task_id(state.agent) == first_task_id, (
                "a user message queued during run #2's startup would be "
                "stamped with no task id"
            )
        thread.join(timeout=60)
        assert not thread.is_alive()
        assert not window.expired, "the window closed before the checks were done"
        assert second.get("error") is None, second.get("error")
        assert isinstance(agent._last_task_id, str) and agent._last_task_id
        assert agent._last_task_id != first_task_id, (
            "run #2 must publish its own task id once allocated"
        )
        assert _persisted_task_id(state.agent) == agent._last_task_id
    finally:
        window.release()
        if thread.ident is not None:
            thread.join(timeout=60)
        server.stop()


def test_concurrent_readers_always_see_a_usable_task_id(
    env: IsolatedKissHome,
) -> None:
    """Hammer the readers from another thread across three real runs.

    Once the agent has run once, no reader may ever observe ``None``
    or an id that is not a real ``task_history`` row id: every id seen
    is one a run persisted.  The reader keeps the distinct ids only (a
    handful) and a sample count, and yields after every read.
    """
    server = StandInModelServer(lambda request: finish_response("f4 done"))
    agent = ChatSorcarAgent("f4-hammer")
    state = agent_state.AgentState("f4-hammer-state", agent=cast(Any, agent))
    observed: set[str] = set()
    samples = [0]
    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            observed.add(_persisted_task_id(state.agent))
            samples[0] += 1
            time.sleep(0)

    thread = threading.Thread(target=reader, daemon=True)
    persisted: set[str] = set()
    try:
        _run_task(env, agent, server, "WARMUP TASK")
        persisted.add(agent._last_task_id or "")
        thread.start()
        for i in range(3):
            _run_task(env, agent, server, f"HAMMER TASK {i}")
            persisted.add(agent._last_task_id or "")
        assert wait_for(lambda: samples[0] > 1000, timeout=10.0)
    finally:
        stop.set()
        if thread.ident is not None:
            thread.join(timeout=30)
        server.stop()
    assert not thread.is_alive()
    assert "" not in persisted and len(persisted) == 4
    # The runs' ids must be real rows of the isolated history database,
    # not merely what the agent attribute says.
    assert persisted <= {row["id"] for row in history_rows()}
    assert observed <= persisted, (
        "a concurrent reader observed an unresolvable task id while a "
        f"follow-up run was starting up: {observed - persisted}"
    )
