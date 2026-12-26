# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: stop button from a subscriber (multi-viewer) tab.

When a second browser/client opens a running task from history,
``_replay_session`` subscribes the new tab to the running task's event
stream via ``printer.subscribe_tab(task_id, viewer_tab_id)``.

If the viewer tab clicks "Stop", the Stop of ``viewer_tab_id`` must
resolve through the printer's per-task subscriber mapping to find the
task's ``stop_event`` and ``task_thread``, set the event, and
force-stop the thread — otherwise the stop is silently ignored (the
viewer tab owns no running ``AgentState``) and the result panel is
never shown to the viewer.
"""

from __future__ import annotations

import queue
import threading
import unittest
from typing import Any

from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core.models import model_info
from kiss.core.tool_interrupt import (
    ToolCallInterrupted,
    end_tool_call,
    new_tool_call,
    register_tool_call,
    unregister_tool_call,
    wait_interruptible,
)
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.server.conftest import stop_task
from kiss.tests.server.parallel_agent_harness import (
    CapturePrinter,
    IsolatedKissHome,
    join_workers,
)
from kiss.tests.server.two_client_harness import TwoClientHarness

# A custom model the admission guard admits without any provider key.
# Its endpoint is never contacted: the agent's ``run`` is replaced.
MODEL = "multi-client-stop-local-model"

HIDDEN_CHAT, SHOWN_CHAT = "chat-rebound-hidden", "chat-rebound-shown"
SOURCE_TAB, OTHER_TAB = "tab-rebound-source", "tab-rebound-other"
HIDDEN_RUN = "run-token-rebound-hidden"


class TestMultiClientStopResolvesSubscriber(unittest.TestCase):
    """Clicking Stop on a subscriber tab must stop the source task."""

    def setUp(self) -> None:
        home = IsolatedKissHome("kiss-multi-client-stop-")
        self.addCleanup(home.cleanup)
        self.repo = home.repo
        self.addCleanup(
            setattr, model_info, "USER_MY_MODELS_PATH", model_info.USER_MY_MODELS_PATH,
        )
        model_info.USER_MY_MODELS_PATH = home.kiss_home / "MY_MODELS.json"
        assert model_info.save_custom_model(
            MODEL, endpoint="http://127.0.0.1:9/v1", api_key="kiss-test-key",
        ) is None
        self.addCleanup(agent_state.agent_states.clear)
        self.printer = CapturePrinter()
        self.server = AgentServer(self.printer)

    def _start_source_task(
        self, task_id: str, tab_id: str, *, tokens: int, cost: float, steps: int,
    ) -> tuple[agent_state.AgentState, threading.Thread]:
        """Register a server-owned state, run a blocking task on it, wait for it to run.

        The agent's ``run`` is a deterministic stub that reports the given
        token/cost/step figures, then blocks until the state's
        ``stop_event`` is set and raises ``KeyboardInterrupt`` — the same
        observable behavior as a real agent interrupted by Stop.  Once
        the thread has started, cleanups set that event and join the
        thread with :func:`join_workers`, so a failed test leaves no task
        behind, or reports it and keeps its home.

        Returns the registered state and the started task thread.
        """
        agent = ChatSorcarAgent("Sorcar")
        stop_event = threading.Event()
        state = agent_state.AgentState(
            task_id, agent=agent, tab_id=tab_id, server_owned=True, stop_event=stop_event,
        )
        state.user_answer_queue = queue.Queue()
        task_started = threading.Event()

        def blocking_run(**kwargs: Any) -> None:
            agent.total_tokens_used = tokens
            agent.budget_used = cost
            agent.step_count = steps
            task_started.set()
            if not stop_event.wait(timeout=60):
                raise RuntimeError("the task was never stopped")
            raise KeyboardInterrupt("Stopped by user")

        agent.run = blocking_run  # type: ignore[assignment]
        agent_state.register(state)

        task_thread = threading.Thread(
            target=self.server._run_task,
            args=({
                "type": "run", "prompt": "long task", "tabId": tab_id, "model": MODEL,
                "workDir": str(self.repo),
            },),
            daemon=True,
        )
        state.task_thread = task_thread
        task_thread.start()
        self.addCleanup(join_workers, [task_thread])
        self.addCleanup(stop_event.set)
        assert task_started.wait(timeout=10), "Task did not start in time"
        return state, task_thread

    def test_stop_from_viewer_tab_stops_source_task(self) -> None:
        """A subscriber tab's stop command must reach the source task.

        Setup:
          - a task runs on source-tab (registered AgentState with
            stop_event and task_thread)
          - viewer-tab is subscribed to the task via
            printer.subscribe_tab(task_id, viewer_tab_id) and owns no
            state of its own

        Action:
          - stop_task(server, viewer_tab_id) is called

        Assert:
          - The source task's stop_event is set
          - The task thread exits
          - A result event with success=False is broadcast
          - A task_stopped event is broadcast
        """
        server = self.server
        task_id = "mcs-task-1"
        source_tab_id = "source-tab"
        viewer_tab_id = "viewer-tab"

        _state, task_thread = self._start_source_task(
            task_id, source_tab_id, tokens=999, cost=0.03, steps=5,
        )

        assert agent_state.find_by_tab(viewer_tab_id) is None

        server.printer.subscribe_tab(task_id, source_tab_id)
        server.printer.subscribe_tab(task_id, viewer_tab_id)

        stop_task(server, viewer_tab_id)

        task_thread.join(timeout=10)
        assert not task_thread.is_alive(), "Source task thread should have been stopped"

        events = list(self.printer.captured)
        result_events = [e for e in events if e.get("type") == "result"]
        stopped_events = [e for e in events if e.get("type") == "task_stopped"]
        status_false_events = [
            e for e in events
            if e.get("type") == "status" and e.get("running") is False
        ]

        assert len(result_events) >= 1, (
            f"Expected a result event, got {len(result_events)}. "
            f"All event types: {[e.get('type') for e in events]}"
        )
        result_ev = result_events[-1]
        assert result_ev.get("success") is False, (
            f"Result should have success=False, got {result_ev.get('success')}"
        )
        assert "stopped" in (result_ev.get("text") or "").lower(), (
            f"Result text should mention 'stopped', got: {result_ev.get('text')}"
        )

        assert len(stopped_events) >= 1, (
            f"Expected task_stopped event. Events: {[e.get('type') for e in events]}"
        )

        assert len(status_false_events) >= 1, (
            "Expected status running=False broadcast"
        )
        # The viewer shows the task under its own tab id: its own copy
        # of the end, marked ``viewer``, labels its tab Stopped and
        # retires a question the task left open there, before the
        # status that ends its spinner.
        viewer_end = [
            e for e in events
            if e.get("tabId") == viewer_tab_id and e.get("type") in ("task_stopped", "status")
        ]
        assert [e["type"] for e in viewer_end] == ["task_stopped", "status"], viewer_end
        launcher_end = next(e for e in stopped_events if e.get("tabId") == source_tab_id)
        assert viewer_end[0] == {**launcher_end, "tabId": viewer_tab_id, "viewer": True}

    def test_stop_from_viewer_shows_result_panel_tokens_and_cost(self) -> None:
        """The result event emitted after a viewer-tab stop must include
        token count, cost, and step count so the result panel renders
        correctly for the viewer."""
        server = self.server
        task_id = "mcs-task-2"
        source_tab_id = "src-2"
        viewer_tab_id = "view-2"

        _state, task_thread = self._start_source_task(
            task_id, source_tab_id, tokens=4200, cost=0.15, steps=12,
        )

        server.printer.subscribe_tab(task_id, source_tab_id)
        server.printer.subscribe_tab(task_id, viewer_tab_id)

        stop_task(server, viewer_tab_id)
        task_thread.join(timeout=10)
        assert not task_thread.is_alive(), "Source task thread should have been stopped"

        result_events = self.printer.events_of_type("result")
        assert len(result_events) >= 1
        r = result_events[-1]
        assert r.get("total_tokens") == 4200, f"Got tokens={r.get('total_tokens')}"
        assert "$0.15" in str(r.get("cost", "")), f"Got cost={r.get('cost')}"
        assert r.get("step_count") == 12, f"Got steps={r.get('step_count')}"

    def test_stop_still_works_for_direct_tab(self) -> None:
        """Stopping from the original (non-subscriber) tab still works
        as before — no regression from the subscriber-resolution logic."""
        task_id = "mcs-task-3"
        tab_id = "direct-tab"

        _state, task_thread = self._start_source_task(
            task_id, tab_id, tokens=100, cost=0.01, steps=2,
        )

        stop_task(self.server, tab_id)
        task_thread.join(timeout=10)
        assert not task_thread.is_alive(), "Direct tab stop should still work"

    def test_stop_from_viewer_when_no_subscription_is_noop(self) -> None:
        """If a tab with no running state and no subscription sends
        stop, nothing crashes — it's a graceful no-op."""
        assert agent_state.find_by_tab("orphan") is None

        stop_task(self.server, "orphan")

    def test_stop_from_unknown_tab_is_noop(self) -> None:
        """Stopping an unknown tab_id is a no-op (pre-existing behavior)."""
        stop_task(self.server, "nonexistent")

    def test_viewer_stop_after_source_tab_fully_closed_is_graceful_noop(
        self,
    ) -> None:
        """Source tab closes while viewer remains; subsequent viewer stop
        gracefully handles the orphaned state without errors.

        End-to-end flow:
          - a task runs on source_tab; viewer_tab subscribes via printer.
          - Source tab's frontend is closed while the task is running →
            ``_close_tab`` marks ``frontend_closed=True`` but keeps the
            ``AgentState`` alive so the running agent can finish (per
            the "Closing a chat tab does NOT stop a running agent"
            invariant).
          - The viewer clicks Stop → the subscriber-resolution path
            finds the still-registered task state and stops the task.
          - The task ends; ``_run_task``'s finally block invokes
            ``_dispose_if_closed`` which unregisters the state because
            ``frontend_closed=True``.
          - The viewer (still open in the frontend) clicks Stop a
            second time — the task's ``AgentState`` is gone and the
            lingering subscription resolves to nothing.  This MUST be
            a graceful no-op: no KeyError, no AttributeError, no
            thread spawn — but it is NOT silent: the tab is told its
            click found nothing to stop.
        """
        server = self.server
        task_id = "mcs-task-close"
        source_tab_id = "src-close"
        viewer_tab_id = "view-close"

        state, task_thread = self._start_source_task(
            task_id, source_tab_id, tokens=50, cost=0.005, steps=1,
        )

        server.printer.subscribe_tab(task_id, source_tab_id)
        server.printer.subscribe_tab(task_id, viewer_tab_id)
        assert viewer_tab_id in server.printer._subscribers[task_id]
        assert source_tab_id in server.printer._subscribers[task_id]

        server._close_tab(source_tab_id)
        assert agent_state.get(task_id) is state
        assert state.frontend_closed is True
        assert viewer_tab_id in server.printer._subscribers[task_id]

        stop_task(server, viewer_tab_id)
        task_thread.join(timeout=10)
        assert not task_thread.is_alive(), (
            "Viewer stop must reach the source task even after the "
            "source frontend closed"
        )

        assert wait_for(lambda: agent_state.get(task_id) is None, timeout=5.0), (
            "Source AgentState should be disposed after task end "
            "because frontend_closed=True"
        )

        events = self.printer.captured
        events_before = len(events)
        stop_task(server, viewer_tab_id)
        # The orphaned stop is a no-op for the task, but it is NOT
        # silent: it tells the tab its click found nothing to stop.
        # Dropping it without a word is what made a mis-targeted click
        # indistinguishable from a task that had not reacted yet
        # (reports/stop_button_delay_2026-08-05.html).
        new_events = events[events_before:]
        assert new_events == [
            {"type": "stop_ack", "accepted": False, "tabId": viewer_tab_id},
        ], f"Stopping an orphaned viewer broadcast {new_events}"

    def test_stop_with_orphan_subscription_pointing_to_missing_source(
        self,
    ) -> None:
        """Forced-orphan test: a subscription entry points at a task id
        that has no registered ``AgentState``.

        ``_find_viewer_task_states`` sees the subscription, but
        ``agent_state.get(task_id)`` returns ``None``.  ``_signal_stop``
        MUST treat this as a no-op rather than dereferencing the
        missing state.
        """
        server = self.server

        viewer_tab_id = "lonely-viewer"
        server.printer.subscribe_tab("ghost-task-id", viewer_tab_id)

        assert agent_state.get("ghost-task-id") is None
        assert viewer_tab_id in server.printer._subscribers.get(
            "ghost-task-id", set(),
        )

        stop_task(server, viewer_tab_id)


def _play_run(
    state: agent_state.AgentState, record: list[str], ready: threading.Event,
) -> None:
    """Play a run's task thread: one ``Bash`` call after another until the run is stopped.

    *ready* is set once the first call is registered.  A call the panel's
    Stop interrupts ends there and the next one starts, as in the agent's
    loop.  The run's end leaves the state as ``_run_task`` does: no thread
    and no stop signal.
    """
    stop = state.stop_event
    assert stop is not None
    try:
        while not stop.is_set():
            call = new_tool_call("Bash")
            register_tool_call(call)
            ready.set()
            try:
                wait_interruptible(stop, 60.0)
                end_tool_call(call)
            except ToolCallInterrupted:
                record.append("interrupted")
            finally:
                unregister_tool_call(call)
    except KeyboardInterrupt:  # the Stop watchdog's, had the thread outlived its grace
        pass
    finally:
        record.append("stopped")
        with agent_state.STATE_LOCK:
            state.stop_event = state.task_thread = None
            state.is_task_active = False


class TestStopFromATabBoundToAnotherChat(TwoClientHarness):
    """The Stop of a tab that a replay bound to another chat than its run's.

    Two tasks run, each launched from its own tab; the worker threads
    are played by the test and everything between them and the page
    (the replay, the routing, the acknowledgements) is the real daemon
    on a loopback connection.
    """

    def setUp(self) -> None:
        super().setUp()
        self.states: dict[str, agent_state.AgentState] = {}
        self.records: dict[str, list[str]] = {HIDDEN_CHAT: [], SHOWN_CHAT: []}
        self.workers: list[threading.Thread] = []
        # Runs after the stops below, before the harness's own cleanups (added first),
        # and joins only the workers that started.
        self.addCleanup(join_workers, self.workers)
        readies: list[threading.Event] = []
        for chat, tab in ((HIDDEN_CHAT, SOURCE_TAB), (SHOWN_CHAT, OTHER_TAB)):
            task_id, _ = th._add_task(f"the task of {chat}", chat_id=chat)
            stop = threading.Event()
            state = agent_state.AgentState(
                task_id, chat_id=chat, tab_id=tab, server_owned=True, is_task_active=True,
                stop_event=stop,
            )
            ready = threading.Event()
            readies.append(ready)
            worker = threading.Thread(
                target=_play_run, args=(state, self.records[chat], ready), daemon=True,
            )
            state.task_thread = worker
            # Started before it is registered: a failed start leaves nothing to undo.
            worker.start()
            self.addCleanup(stop.set)
            self.workers.append(worker)
            self.states[chat] = state
            agent_state.register(state)
            self.server._printer.subscribe_tab(task_id, tab)
        self.states[HIDDEN_CHAT].client_run_token = HIDDEN_RUN
        for ready in readies:
            self.assertTrue(ready.wait(timeout=10), "a run never started its tool call")

    def _acks(self, count: int) -> list[bool]:
        """Whether each of the first *count* Stops of ``SOURCE_TAB`` was accepted, once sent."""
        page = self.clients[0]
        self.wait_for(
            lambda: len(page.of_type("stop_ack", tabId=SOURCE_TAB)) >= count,
            what=f"{count} stop acknowledgements",
        )
        return [bool(ack["accepted"]) for ack in page.of_type("stop_ack", tabId=SOURCE_TAB)]

    def test_stop_reaches_the_task_the_tab_shows(self) -> None:
        """A Stop pressed in a tab is for the task the tab shows, as what is typed there is.

        ``SOURCE_TAB`` launched the task of ``HIDDEN_CHAT`` and was then
        resumed onto ``SHOWN_CHAT``, whose task runs too.  Its Stop and
        the Stop of a tool-call panel went to the run the tab launched
        and no longer shows: the task on screen ran on, and one its
        user could not see was cancelled.
        """
        agent = self.server._agent_server
        hidden, shown = self.states[HIDDEN_CHAT], self.states[SHOWN_CHAT]
        hidden_record, shown_record = self.records[HIDDEN_CHAT], self.records[SHOWN_CHAT]
        page = self.open_client("page")
        page.send({"type": "resumeSession", "chatId": SHOWN_CHAT, "tabId": SOURCE_TAB})
        self.wait_for(
            lambda: agent._find_viewer_task_states(SOURCE_TAB) == [shown],
            what="the tab subscribed to the task of the chat it shows",
        )
        self.assertIs(agent_state.find_by_tab(SOURCE_TAB), hidden, "the run keeps the tab's state")

        # A panel's Stop names its tool, and both tasks run one of that name.
        page.send({"type": "interruptTool", "tabId": SOURCE_TAB, "toolName": "Bash"})
        self.wait_event(page, "tool_interrupt_ack", tabId=SOURCE_TAB, accepted=True)
        self.wait_for(lambda: hidden_record + shown_record, what="a tool call interrupted")
        self.assertEqual((hidden_record, shown_record), ([], ["interrupted"]))

        page.send({"type": "stop", "tabId": SOURCE_TAB})
        self.assertEqual(self._acks(1), [True])
        self.wait_for(
            lambda: "stopped" in hidden_record + shown_record, what="a task stopped",
        )
        self.assertEqual((hidden_record, shown_record), ([], ["interrupted", "stopped"]))
        self.workers[1].join(timeout=30)

        # The chat the tab shows runs nothing now: there is no task to
        # stop from it, and the one it does not show is not stopped instead.
        page.send({"type": "stop", "tabId": SOURCE_TAB})
        self.assertEqual(self._acks(2), [True, False])
        self.assertEqual(hidden_record, [])
        self.assertTrue(self.workers[0].is_alive(), "the hidden task was stopped")

        # A Stop naming the hidden run by its token is for that run, whatever the tab shows.
        page.send({"type": "stop", "tabId": SOURCE_TAB, "taskId": HIDDEN_RUN})
        self.assertEqual(self._acks(3), [True, False, True])
        self.wait_for(lambda: hidden_record == ["stopped"], what="the named run stopped")

    def test_navigation_steps_through_the_chat_the_tab_shows(self) -> None:
        """Arrow navigation in the tab walks the chat it shows, not the one its run is in.

        The lookup named the launching run's chat, in which the shown
        chat's task has no neighbour, so navigation found nothing.
        """
        agent = self.server._agent_server
        shown = self.states[SHOWN_CHAT]
        later_id, _ = th._add_task("a later task", chat_id=SHOWN_CHAT)
        page = self.open_client("page")
        page.send({"type": "resumeSession", "chatId": SHOWN_CHAT, "tabId": SOURCE_TAB})
        self.wait_for(
            lambda: agent._find_viewer_task_states(SOURCE_TAB) == [shown],
            what="the tab bound to the chat it shows",
        )
        page.send({
            "type": "getAdjacentTask", "tabId": SOURCE_TAB, "taskId": later_id,
            "direction": "prev",
        })
        event = self.wait_event(page, "adjacent_task_events", tabId=SOURCE_TAB)
        self.assertEqual(event["task_id"], shown.task_id)

    def _refused_submit_lowers(self, page: Any, count: int) -> bool:
        """Submit on ``SOURCE_TAB``; whether its refusal (the *count*-th) lowered the tab."""
        lowered = len(page.of_type("status", running=False, tabId=SOURCE_TAB))
        page.send({
            "type": "submit", "prompt": "a new task", "model": "", "attachments": [],
            "tabId": SOURCE_TAB,
        })
        self.wait_for(
            lambda: len(page.of_type("error", code="prompt_refused", tabId=SOURCE_TAB)) >= count,
            what=f"refusal {count}",
        )
        return len(page.of_type("status", running=False, tabId=SOURCE_TAB)) > lowered

    def test_a_refused_submit_shows_the_chat_the_tab_shows_as_it_is(self) -> None:
        """A submit refused because the tab's hidden run goes on leaves the shown chat as it is.

        Shown a running chat, the tab stays busy.  Shown an idle chat,
        it is lowered again: the check of the hidden run alone left
        the idle chat shown running until that run ended.
        """
        agent = self.server._agent_server
        page = self.open_client("page")
        page.send({"type": "resumeSession", "chatId": SHOWN_CHAT, "tabId": SOURCE_TAB})
        self.wait_for(
            lambda: agent._find_viewer_task_states(SOURCE_TAB) == [self.states[SHOWN_CHAT]],
            what="the tab bound to the running chat",
        )
        self.assertFalse(self._refused_submit_lowers(page, 1))

        idle_chat = "chat-rebound-idle"
        th._add_task("a finished task", chat_id=idle_chat)
        page.send({"type": "resumeSession", "chatId": idle_chat, "tabId": SOURCE_TAB})
        self.wait_for(
            lambda: agent._find_viewer_task_states(SOURCE_TAB) == [],
            what="the tab bound to the idle chat",
        )
        self.assertTrue(self._refused_submit_lowers(page, 2))
        self.assertTrue(self.workers[0].is_alive(), "the hidden run goes on")


if __name__ == "__main__":
    unittest.main()
