# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests confirming the fixes for cross-tab state-isolation violations.

Covers the following violations from the earlier audit that the user
asked to fix:

- A7: Printer usage offsets must be per-task, not shared.
- C1: ``_cmd_get_adjacent_task`` must not fall back to the globally
  latest chat when the tab has no chat association.
- C2: ``_replay_session`` with an empty ``tab_id`` must not
  synthesize a phantom registry entry keyed by ``chat_id``.
- C4: a Stop without a tab id must not stop every tab's task.

B4 (``adjacent_task_events`` always carries a ``tabId``) is pinned by
``test_tab_routing_subset.TestAdjacentTaskRouted.test_no_tab_id_still_tags_event``.

All tests use real ``AgentServer`` instances (no mocks).
"""

from __future__ import annotations

import functools
import shutil
import tempfile
import threading
import unittest

import kiss.agents.sorcar.persistence as th
from kiss.server import agent_state
from kiss.tests.server.conftest import (
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
    run_workers,
    stop_task,
)


class TestA7PrinterOffsetsAreIsolated(unittest.TestCase):
    """A7: per-task token/budget/step offsets in the printer."""

    def test_offsets_are_per_task_via_thread_local(self) -> None:
        server, _ = make_capturing_server()
        printer = server.printer
        printer._thread_local.task_id = "A"
        printer.tokens_offset = 100
        printer.budget_offset = 1.5
        printer.steps_offset = 5

        printer._thread_local.task_id = "B"
        assert printer.tokens_offset == 0
        assert printer.budget_offset == 0.0
        assert printer.steps_offset == 0

        printer._thread_local.task_id = "A"
        assert printer.tokens_offset == 100
        assert printer.budget_offset == 1.5
        assert printer.steps_offset == 5

    def test_offsets_concurrent_threads_do_not_clobber(self) -> None:
        server, _ = make_capturing_server()
        printer = server.printer
        barrier = threading.Barrier(2, timeout=10)
        results: dict[str, tuple[int, float, int]] = {}

        def worker(tid: str, vals: tuple[int, float, int]) -> None:
            printer._thread_local.task_id = tid
            printer.tokens_offset = vals[0]
            printer.budget_offset = vals[1]
            printer.steps_offset = vals[2]
            barrier.wait()
            results[tid] = (
                printer.tokens_offset,
                printer.budget_offset,
                printer.steps_offset,
            )

        errors = run_workers(
            [
                functools.partial(worker, "A", (100, 1.5, 5)),
                functools.partial(worker, "B", (200, 2.5, 7)),
            ],
            timeout=30,
        )
        assert errors == []
        assert results == {"A": (100, 1.5, 5), "B": (200, 2.5, 7)}

    def test_cleanup_task_drops_offsets(self) -> None:
        server, _ = make_capturing_server()
        printer = server.printer
        printer._thread_local.task_id = "A"
        printer.tokens_offset = 42
        printer.cleanup_task("A")
        printer._thread_local.task_id = "A"
        assert printer.tokens_offset == 0


class _SeededChatCase(unittest.TestCase):
    """Run on a private history database holding two tasks of chat ``seeded-chat``."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)
        agent_state.agent_states.clear()
        self.first, _ = th._add_task("first task", chat_id="seeded-chat")
        self.second, _ = th._add_task("second task", chat_id="seeded-chat")

    def tearDown(self) -> None:
        agent_state.agent_states.clear()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir)


class TestC1AdjacentTaskNoGlobalFallback(_SeededChatCase):
    """C1: no fallback to globally-latest chat when the tab has no chat id.

    When neither a registered agent state nor a ``_tab_chat_views``
    association exists for the tab (freshly created tab),
    ``_cmd_get_adjacent_task`` must look up an empty chat id rather
    than silently falling back to the globally most-recent history
    row, which would make arrow-key navigation traverse *another*
    tab's conversation.
    """

    def test_unbound_tab_gets_no_task_of_the_latest_chat(self) -> None:
        server, events = make_capturing_server()
        # Positive control: the seeded chat does have a task before the second.
        server._get_adjacent_task("seeded-chat", self.second, "prev", tab_id="P")
        server._cmd_get_adjacent_task({
            "type": "getAdjacentTask", "tabId": "T",
            "taskId": self.second, "direction": "prev",
        })
        found = {
            e["tabId"]: e["task_id"] for e in events if e.get("type") == "adjacent_task_events"
        }
        assert found == {"P": self.first, "T": None}, found


class TestC2ReplayRequiresTabId(_SeededChatCase):
    """C2: _replay_session with empty tab_id must not synthesize phantom state."""

    def test_empty_tab_id_does_not_create_state_keyed_by_chat_id(self) -> None:
        server, events = make_capturing_server()
        server._replay_session("seeded-chat", tab_id="")
        assert events == []
        assert "seeded-chat" not in agent_state.agent_states
        assert "" not in server._tab_chat_views
        assert "seeded-chat" not in server._tab_chat_views
        # Positive control: the same chat replays into a named tab.
        server._replay_session("seeded-chat", tab_id="T")
        assert server._tab_chat_views.get("T") == "seeded-chat"
        assert any(e.get("type") == "task_events" for e in events), events


class TestC4StopRequiresTabId(unittest.TestCase):
    """C4: a Stop without a tab id must not stop every tab's task."""

    def tearDown(self) -> None:
        agent_state.agent_states.clear()

    def test_stop_without_tab_id_is_no_op(self) -> None:
        server, _ = make_capturing_server()
        release = threading.Event()
        threads = [
            threading.Thread(target=release.wait, args=(30,), daemon=True) for _ in range(2)
        ]
        stop_events = [threading.Event(), threading.Event()]
        try:
            for i, (thread, stop_event) in enumerate(zip(threads, stop_events, strict=True)):
                thread.start()
                agent_state.register(agent_state.AgentState(
                    f"task-{i}", tab_id=str(i), server_owned=True,
                    stop_event=stop_event, task_thread=thread,
                ))
            stop_task(server, None)  # type: ignore[arg-type]
            assert not any(e.is_set() for e in stop_events)
            # Positive control: a Stop naming tab 0 stops that task alone.
            stop_task(server, "0")
            assert [e.is_set() for e in stop_events] == [True, False]
        finally:
            release.set()
            for thread in threads:
                thread.join(10)
        assert not any(thread.is_alive() for thread in threads)


if __name__ == "__main__":
    unittest.main()
