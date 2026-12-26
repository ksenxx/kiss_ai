# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: modelPick wire order always matches override membership.

Concurrency-audit fix C2 (tmp/audit-server-scout-printer.md):
``subscribe_tab``'s catch-up and ``broadcast_agent_model_pick``
updated ``_model_override_tabs`` under ``_lock`` but broadcast the
``modelPick`` AFTER releasing it, so a racing ``restore_model_pick``
could interleave between the state write and the broadcast: the
restore discarded the tab's membership and broadcast the user's model
first, then the resumed agent broadcast repainted the DEAD agent's
model — with the tab no longer in ``_model_override_tabs``, no later
restore could repair the label (restore early-returns for
non-members).

The fix serialises {override-state update + broadcast} in the three
methods with ``_model_pick_lock``, making the last ``modelPick`` on
the wire always agree with the final membership state.

Real printers only: the agent-side call is held (:class:`Pause`) inside
that window, and the racing call must be seen waiting for
``_model_pick_lock`` before the hold is released.
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from collections.abc import Callable
from functools import partial
from types import CodeType
from typing import Any

from kiss.core.locked import locked_call
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.pause import Pause, on_thread

_WAIT = 30.0
_WIRE_CODE = MemoryPrinter.broadcast_model_pick.__code__  # after the state write
_PICK_WRITE_CODE = MemoryPrinter._remember_agent_model_pick.__code__  # after the snapshot


def _wire(printer: MemoryPrinter, tab_id: str) -> list[tuple[Any, Any]]:
    """Return ``(source, model)`` of the ``modelPick`` events emitted for *tab_id*, in order."""
    return [
        (e.get("source"), e.get("model"))
        for e in printer.emitted
        if e.get("type") == "modelPick" and e.get("tabId") == tab_id
    ]


def _waits_for_model_pick_lock(printer: MemoryPrinter, thread: threading.Thread) -> bool:
    """True when *thread*'s innermost frame is ``locked_call`` taking ``_model_pick_lock``."""
    frame = sys._current_frames().get(thread.ident or 0)
    return (
        frame is not None
        and frame.f_code is locked_call.__code__
        and frame.f_locals.get("lock") is printer._model_pick_lock
    )


def _wait_blocked_on_model_pick_lock(printer: MemoryPrinter, thread: threading.Thread) -> None:
    """Return once *thread* waits for ``_model_pick_lock``: seen there twice, 50 ms apart.

    A take of a free lock is over in microseconds, so only a thread
    waiting for the held lock is seen there twice.
    """
    deadline = time.monotonic() + _WAIT
    while time.monotonic() < deadline and thread.is_alive():
        if _waits_for_model_pick_lock(printer, thread):
            time.sleep(0.05)
            if _waits_for_model_pick_lock(printer, thread):
                return
        time.sleep(0.01)
    raise AssertionError("the racing call never waited for _model_pick_lock")


def _call_noting_errors(errors: list[BaseException], call: Callable[[], object]) -> None:
    """Run *call*, appending what it raises to *errors*."""
    try:
        call()
    except BaseException as exc:  # surfaced by _race's assertion
        errors.append(exc)


def _race(
    printer: MemoryPrinter,
    held: Callable[[], object],
    hold_code: CodeType,
    racing: Callable[[], object],
) -> None:
    """Run *held* on a thread held at the entry of *hold_code*, and *racing* meanwhile.

    *racing* must wait for ``_model_pick_lock`` while *held* is held;
    both threads are released and joined (bounded) on every path.
    """
    errors: list[BaseException] = []
    holder = threading.Thread(target=_call_noting_errors, args=(errors, held), daemon=True)
    racer = threading.Thread(target=_call_noting_errors, args=(errors, racing), daemon=True)
    with Pause(hold_code, partial(on_thread, holder)) as pause:
        try:
            holder.start()
            assert pause.paused.wait(_WAIT), "the held call never reached its window"
            racer.start()
            _wait_blocked_on_model_pick_lock(printer, racer)
        finally:
            pause.release()
            for thread in (holder, racer):
                if thread.ident is not None:
                    thread.join(_WAIT)
    assert not holder.is_alive() and not racer.is_alive()
    assert not pause.expired
    assert errors == []


class ModelPickBroadcastOrderTest(unittest.TestCase):
    """Wire order of agent/restore picks matches the override state."""

    def test_serial_catch_up_then_restore(self) -> None:
        """Baseline: catch-up then restore ends on the user's model."""
        printer = MemoryPrinter()
        # Seed the task's override the way a running agent does (no
        # watcher yet, so nothing is broadcast).
        printer.broadcast_agent_model_pick("agent-model", "", "conc2-task")
        printer.subscribe_tab("conc2-task", "tab-serial")
        printer.restore_model_pick("user-model", "tab-serial")
        self.assertEqual(
            _wire(printer, "tab-serial"),
            [("agent", "agent-model"), ("restore", "user-model")],
        )
        self.assertNotIn("tab-serial", printer._model_override_tabs)

    def test_subscribe_catch_up_vs_restore(self) -> None:
        """A restore racing subscribe_tab's catch-up waits for its wire copy."""
        printer = MemoryPrinter()
        printer.broadcast_agent_model_pick("agent-model", "", "conc2-sub")
        _race(
            printer,
            partial(printer.subscribe_tab, "conc2-sub", "tab-sub"),
            _WIRE_CODE,
            partial(printer.restore_model_pick, "user-model", "tab-sub"),
        )
        self.assertEqual(
            _wire(printer, "tab-sub"), [("agent", "agent-model"), ("restore", "user-model")],
        )
        self.assertNotIn("tab-sub", printer._model_override_tabs)

    def test_agent_pick_vs_restore(self) -> None:
        """A restore racing broadcast_agent_model_pick waits for its wire copy."""
        printer = MemoryPrinter()
        printer.subscribe_tab("conc2-agent", "tab-agent")
        _race(
            printer,
            partial(printer.broadcast_agent_model_pick, "agent-model", "tab-agent", "conc2-agent"),
            _WIRE_CODE,
            partial(printer.restore_model_pick, "user-model", "tab-agent"),
        )
        self.assertEqual(
            _wire(printer, "tab-agent"), [("agent", "agent-model"), ("restore", "user-model")],
        )
        self.assertNotIn("tab-agent", printer._model_override_tabs)


class ModelPickCleanupRaceTest(unittest.TestCase):
    """Review finding 4: cleanup writers are serialized with picks.

    ``cleanup_tab`` / ``cleanup_task`` used to mutate the model-
    override lifecycle state under only ``_lock``, so an agent pick
    paused between its target snapshot and its state write could
    resume AFTER a cleanup and resurrect the cleaned state: the closed
    tab reappeared in ``_model_override_tabs`` (with a trailing stale
    ``modelPick`` on the wire), and a completed task's
    ``_task_model_override`` entry was recreated, feeding the dead
    agent's model to every later subscriber.  With both cleanups
    taking ``_model_pick_lock`` the pick-vs-cleanup pair serializes,
    and the pick refuses a task already in ``_closed_tasks``.
    """

    def test_cleanup_tab_is_not_resurrected_by_a_paused_pick(self) -> None:
        printer = MemoryPrinter()
        printer.subscribe_tab("task", "tab")
        _race(
            printer,
            partial(printer.broadcast_agent_model_pick, "agent-model", "", "task"),
            _PICK_WRITE_CODE,
            partial(printer.cleanup_tab, "tab"),
        )
        # Serial order pick → cleanup: the cleaned tab stays gone.
        self.assertNotIn("tab", printer._model_override_tabs)
        self.assertEqual(printer._fanout_targets("task"), [])

    def test_cleanup_task_override_is_not_resurrected(self) -> None:
        printer = MemoryPrinter()
        printer.subscribe_tab("task", "tab")
        _race(
            printer,
            partial(printer.broadcast_agent_model_pick, "agent-model", "", "task"),
            _PICK_WRITE_CODE,
            partial(printer.cleanup_task, "task"),
        )
        # Serial order pick → cleanup: the completed task's
        # override stays gone, and a later subscriber must NOT
        # catch up to the dead agent's model.
        self.assertNotIn("task", printer._task_model_override)
        printer.subscribe_tab("task", "later-tab")
        self.assertEqual(
            _wire(printer, "later-tab"), [],
            "a later subscriber caught up to a dead agent's model",
        )

    def test_pick_after_cleanup_task_never_stores_the_override(self) -> None:
        """A pick that starts AFTER its task was cleaned up must not
        resurrect ``_task_model_override`` — nothing would ever pop it
        again and later subscribers would catch up to the dead agent's
        model.  The transient broadcast itself still reaches the
        lingering subscribers (the linger window exists precisely for
        post-task broadcasts, see ``_transient_targets``)."""
        printer = MemoryPrinter()
        printer.subscribe_tab("task", "tab")
        printer.cleanup_task("task")
        printer.broadcast_agent_model_pick("agent-model", "", "task")
        self.assertNotIn(
            "task", printer._task_model_override,
            "a closed task's model override was resurrected",
        )
        # A later subscriber must not catch up to the dead model.
        printer.subscribe_tab("task", "later-tab")
        self.assertEqual(
            _wire(printer, "later-tab"), [],
            "a later subscriber caught up to a dead agent's model",
        )


if __name__ == "__main__":
    unittest.main()
