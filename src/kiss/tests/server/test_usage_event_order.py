# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A step's ``usage_info`` never lowers the totals a side channel published (P191-9).

A step adds the task's banked totals (the printer's usage offsets) to its
session's counters.  It read them, and recorded its event later: a side
channel that banked a charge and published the task's new totals in
between was followed in the transcript by the step's event without that
charge, and a task killed there was recovered from the lower totals.

Real printers; the step's thread is held between the two with the
``sys.monitoring`` pause of :mod:`kiss.tests.server.pause`.

The history stores the events in the order they are recorded in: a
printer without a transport recorded an event and queued it for the
history as two steps, so the side channel's totals could be stored
ahead of the step's event that the transcript shows before them.
"""

from __future__ import annotations

import functools
import threading

import pytest

from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar.persistence import usage_totals_event
from kiss.server.json_printer import JsonPrinter
from kiss.server.web_server import WebPrinter
from kiss.tests.server.pause import Pause, on_thread
from kiss.tests.server.test_ask_side_channel import _register_running_task, clear_agent_states

TASK = "task-of-the-step"


def _print_step_usage(printer: JsonPrinter, task: str = TASK) -> None:
    """One step of *task*, on its own thread: two steps and 100 tokens for $1 so far."""
    printer.adopt_thread_binding(task)
    printer.print(
        "Steps: 2", type="usage_info", total_tokens=100, cost="$1.0000", cost_usd=1.0,
        total_steps=2, model="a-model",
    )


def _totals(events: list[dict]) -> list[tuple[float, int, int, list[float | int]]]:
    """The totals and the stamp of each usage event among *events*, in order."""
    return [
        (event["cost_usd"], event["total_tokens"], event["total_steps"], event["banked"])
        for event in events if event["type"] == "usage_info"
    ]


def _usage(printer: JsonPrinter) -> list[tuple[float, int, int, list[float | int]]]:
    """The totals and the stamp of each usage event recorded for the task, in order."""
    return _totals(printer.peek_recording_for_task(TASK))


def _publish_charge(printer: JsonPrinter, task: str) -> None:
    """What a side channel does (task_update._publish_charge): bank $0.50, 70 tokens and a
    step on *task*, then publish the task's new totals."""
    printer.set_usage_offsets(task, 1.5, 70, 1)
    printer.broadcast({**usage_totals_event(task, 170, 2.5, 3), "banked": [1.5, 70, 1]})


def test_the_history_stores_a_task_s_usage_events_in_the_recorded_order() -> None:
    """The step's thread is held as it queues its recorded event for the history.  The side
    channel's totals, published meanwhile, are recorded and stored behind it."""
    task = th._add_task("a task")[0]
    _register_running_task(task, "tab-of-the-task")
    try:
        printer = JsonPrinter()
        printer.ensure_recording_for_task(task)
        printer.set_usage_offsets(task, 1.0, 0, 0)
        step = threading.Thread(target=_print_step_usage, args=(printer, task), daemon=True)
        bank = threading.Thread(target=_publish_charge, args=(printer, task), daemon=True)
        held = Pause(th._queue_chat_event.__code__, functools.partial(on_thread, step))
        with held:
            step.start()
            assert held.paused.wait(30), "the step never queued its event"
            bank.start()
            bank.join(0.5)  # it waits for the step, or (before the fix) is done by now
            held.release()
            step.join(30)
            bank.join(30)
        assert not step.is_alive() and not bank.is_alive()
        th._flush_chat_events(task)
        stored = th._load_chat_events_by_task_id(task)
        assert stored is not None
        recorded = _totals(printer.peek_recording_for_task(task))
        assert recorded == [(2.0, 100, 2, [1.0, 0, 0]), (2.5, 170, 3, [1.5, 70, 1])]
        assert _totals(stored["events"]) == recorded  # type: ignore[arg-type]
    finally:
        clear_agent_states()


@pytest.mark.parametrize("printer_class", [JsonPrinter, WebPrinter])
@pytest.mark.parametrize("bank_first", [True, False], ids=["bank-overtakes-step", "step-first"])
def test_the_last_usage_event_holds_the_step_and_the_bank(
    printer_class: type[JsonPrinter], bank_first: bool
) -> None:
    printer = printer_class()
    printer.ensure_recording_for_task(TASK)
    printer.set_usage_offsets(TASK, 1.0, 0, 0)  # $1 banked before this session
    step = threading.Thread(target=_print_step_usage, args=(printer,), daemon=True)
    held = Pause(printer_class.broadcast.__code__, functools.partial(on_thread, step))
    with held:
        step.start()
        assert held.paused.wait(30), "the step never reached its broadcast"
        if not bank_first:
            held.release()
            step.join(30)
        _publish_charge(printer, TASK)
        held.release()
        step.join(30)
    assert not step.is_alive()
    after_bank = (2.5, 170, 3, [1.5, 70, 1])
    before_bank = (2.0, 100, 2, [1.0, 0, 0])
    assert _usage(printer) == [after_bank if bank_first else before_bank, after_bank]
    # The step's own fields are those of the step, whichever offsets it was recorded with.
    (step_event,) = [e for e in printer.peek_recording_for_task(TASK) if e.get("text")]
    assert (step_event["text"], step_event["model"]) == ("Steps: 2", "a-model")
    assert step_event["cost"] == ("$2.5000" if bank_first else "$2.0000")
