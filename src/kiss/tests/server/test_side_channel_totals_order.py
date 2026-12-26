# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A side channel's totals never follow a step's higher totals in a task's transcript.

A side channel (an ``/ask`` answer, a task update, a finished sub-task) banks its spend on
the running task and publishes the task's new live totals as a ``usage_info``
(``task_update._publish_charge``).  It read the totals and broadcast them later: a step of
the task recorded in between, its session's counters already grown, was followed in the
transcript by the side channel's lower totals, which a ``run_agent`` caller and the recovery
of a killed task take as the task's cost.

A real printer, agent and session executor; the side channel is held between its read and
its broadcast with the ``sys.monitoring`` pause of :mod:`kiss.tests.server.pause`.

The read-and-record step takes the daemon's locks in the order every other path does: the
state lock (the printer resolves a task's persisted id under it) before the printer's
delivery lock.  A viewer attaches to a task in that order, and must not meet a side channel
that holds the delivery lock and waits for the state lock.
"""

from __future__ import annotations

import functools
import threading

import pytest

from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.kiss_agent import KISSAgent
from kiss.server.agent_state import STATE_LOCK
from kiss.server.json_printer import JsonPrinter
from kiss.server.task_update import charge_side_channel_usage
from kiss.server.web_server import WebPrinter
from kiss.tests.server.pause import Pause, on_thread


def _take_a_step(
    printer: JsonPrinter, task: str, session: KISSAgent, printed: threading.Event,
) -> None:
    """The task's next step, on its thread: the session has spent $2 on 200 tokens in 3 steps."""
    printer.adopt_thread_binding(task)
    session.budget_used, session.total_tokens_used, session.step_count = 2.0, 200, 3
    printer.print(
        "Steps: 3", type="usage_info", total_tokens=200, cost="$2.0000", cost_usd=2.0,
        total_steps=3, model="a-model",
    )
    printed.set()


def _attach(printer: JsonPrinter, got: list[bool]) -> None:
    """The locks of a viewer that attaches to a task, in its order (``server.py``): the state
    lock, then the delivery lock.  Add to *got* whether the delivery lock came within 5 s."""
    with STATE_LOCK:
        got.append(printer.delivery_lock.acquire(timeout=5))
        if got[0]:
            printer.delivery_lock.release()


def _a_task_in_flight(printer: JsonPrinter) -> tuple[str, SorcarAgent, KISSAgent]:
    """A task of *printer* and its agent, whose session has spent $1 on 100 tokens in 2 steps."""
    task = th._add_task("a task with a side channel")[0]
    printer.ensure_recording_for_task(task)
    agent = SorcarAgent("task-with-a-side-channel")
    agent.printer = printer
    agent.last_task_id = task  # type: ignore[attr-defined]  # as ChatSorcarAgent exposes it
    session = KISSAgent("its-session")
    session.budget_used, session.total_tokens_used, session.step_count = 1.0, 100, 2
    agent._current_executor = session
    return task, agent, session


@pytest.mark.parametrize("printer_class", [JsonPrinter, WebPrinter])
def test_a_viewer_that_attaches_during_a_charge_gets_the_delivery_lock(
    printer_class: type[JsonPrinter],
) -> None:
    """A viewer attaches while the side channel is between its read and its broadcast.  The
    viewer waits for the side channel and then has both locks; the side channel is not left
    with the delivery lock, waiting for the state lock the viewer holds."""
    printer = printer_class()
    task, agent, _ = _a_task_in_flight(printer)
    got: list[bool] = []
    bank = threading.Thread(
        target=charge_side_channel_usage, args=(printer, agent, task, 0.5, 70, 1), daemon=True,
    )
    viewer = threading.Thread(target=_attach, args=(printer, got), daemon=True)
    held = Pause(th.usage_totals_event.__code__, functools.partial(on_thread, bank))
    with held:
        bank.start()
        assert held.paused.wait(30), "the side channel never built its totals event"
        viewer.start()
        viewer.join(0.5)  # the viewer waits for a lock of the side channel, whichever it is
        held.release()
        bank.join(30)
        viewer.join(30)
    assert not bank.is_alive() and not viewer.is_alive()
    assert got == [True]


@pytest.mark.parametrize("printer_class", [JsonPrinter, WebPrinter])
def test_a_step_recorded_during_a_charge_is_not_followed_by_lower_totals(
    printer_class: type[JsonPrinter],
) -> None:
    """The side channel has banked $0.50 and read the task's totals ($1.50) when the task's
    next step ends ($2.50 with the bank).  The step's event is recorded behind the side
    channel's, so the transcript ends with the higher totals."""
    printer = printer_class()
    task, agent, session = _a_task_in_flight(printer)
    printed = threading.Event()
    bank = threading.Thread(
        target=charge_side_channel_usage, args=(printer, agent, task, 0.5, 70, 1), daemon=True,
    )
    step = threading.Thread(
        target=_take_a_step, args=(printer, task, session, printed), daemon=True,
    )
    held = Pause(th.usage_totals_event.__code__, functools.partial(on_thread, bank))
    with held:
        bank.start()
        assert held.paused.wait(30), "the side channel never built its totals event"
        step.start()
        printed.wait(0.5)  # the step waits for the side channel, or (before the fix) is recorded
        held.release()
        bank.join(30)
        step.join(30)
    assert not bank.is_alive() and not step.is_alive()
    usage = [
        (event["cost_usd"], event["total_tokens"], event["total_steps"], event["banked"])
        for event in printer.peek_recording_for_task(task) if event["type"] == "usage_info"
    ]
    assert usage == [(1.5, 170, 3, [0.5, 70, 1]), (2.5, 270, 4, [0.5, 70, 1])]
