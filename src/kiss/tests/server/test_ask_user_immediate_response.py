# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests guarding the immediacy of ``ask_user_question``.

Two complementary bugs delayed (or dropped) the user's answer reaching
the agent thread after the user clicked "Submit":

1. ``_TaskRunnerMixin._await_user_response`` polled the task's
   ``user_answer_queue`` with ``q.get(timeout=0.5)``.  Even though
   ``Queue.put`` notifies a waiting consumer immediately, the loop's
   stop-event branch meant any failure to notify (e.g. the answer
   was routed to a different queue) gave a worst-case half-second
   wait per iteration and an unbounded total wait before the stop
   event eventually fires.

2. ``_CommandsMixin._cmd_user_answer`` only looked up the queue under
   the answer's exact ``tabId``.  When the askUser broadcast was
   fan-stamped per subscriber, a viewer tab that submitted the
   answer carried its own tab id — but only the task's own agent
   state held a live ``user_answer_queue``.  The answer was silently
   dropped and the agent thread waited until the task was eventually
   cancelled, surfacing as "the user's response is sometimes not
   responded to immediately".

These tests exercise the post-fix behaviour: an answer put while the
waiter is blocked on the queue wakes it, a stop wakes it too, and a
userAnswer from a co-subscriber tab still reaches the task's queue.
Each waiter is observed blocked inside the queue's condition wait
before the answer is sent, so the wake-up itself is what is tested;
no wall-clock latency is asserted (scheduling under a loaded parallel
run makes such bounds meaningless).
"""

from __future__ import annotations

import queue
import threading
import unittest

from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for


def _register_task_state(
    task_id: str, tab_id: str, q: queue.Queue[str] | None,
) -> agent_state.AgentState:
    """Register a server-owned running-task state carrying *q*."""
    state = agent_state.AgentState(
        task_id,
        tab_id=tab_id,
        server_owned=True,
        is_task_active=True,
    )
    state.user_answer_queue = q
    agent_state.register(state)
    return state


def _blocked_on(q: queue.Queue[str]) -> bool:
    """Whether a thread is blocked in *q*'s ``get`` (waiting on its condition)."""
    with q.mutex:
        return bool(q.not_empty._waiters)  # type: ignore[attr-defined]


class TestAwaitUserResponseWakeup(unittest.TestCase):
    """A waiter blocked in ``_await_user_response`` is woken by an answer or a stop."""

    def setUp(self) -> None:
        self.server = AgentServer()
        # Registered first, so it runs after every waiter's cleanup.
        self.addCleanup(agent_state.agent_states.clear)

    def _start_waiter(
        self, task_id: str, q: queue.Queue[str],
    ) -> tuple[threading.Event, threading.Event, dict[str, str]]:
        """Block a thread in ``_await_user_response(q)`` for *task_id*.

        Returns:
            The waiter's stop event, its finished event and its outcome
            (``"answer"`` or ``"stopped"``).
        """
        stop = threading.Event()
        finished = threading.Event()
        outcome: dict[str, str] = {}

        def wait_for_answer() -> None:
            self.server.printer._thread_local.task_id = task_id
            self.server.printer._thread_local.stop_event = stop
            try:
                outcome["answer"] = self.server._await_user_response(q)
            except KeyboardInterrupt:
                outcome["stopped"] = "yes"
            finished.set()

        waiter = threading.Thread(target=wait_for_answer, daemon=True)
        waiter.start()
        self.addCleanup(self._stop_waiter, stop, waiter)
        self.assertTrue(
            wait_for(lambda: _blocked_on(q), timeout=30.0),
            "the waiter never blocked on the answer queue",
        )
        return stop, finished, outcome

    def _stop_waiter(self, stop: threading.Event, waiter: threading.Thread) -> None:
        """Stop the waiter and fail when it does not end."""
        stop.set()
        waiter.join(timeout=30.0)
        self.assertFalse(waiter.is_alive(), "the waiter never ended")

    def test_put_wakes_blocked_waiter(self) -> None:
        """A ``put`` from another thread wakes the blocked waiter."""
        q: queue.Queue[str] = queue.Queue(maxsize=1)
        _register_task_state("task-A", "tab-A", q)
        self.server.printer.subscribe_tab("task-A", "tab-A")
        _stop, finished, outcome = self._start_waiter("task-A", q)

        q.put_nowait("the answer")
        self.assertTrue(finished.wait(timeout=30.0), "the answer never woke the waiter")
        self.assertEqual(outcome, {"answer": "the answer"})

    def test_stop_event_unblocks_waiter(self) -> None:
        """Setting the stop event wakes the blocked waiter with ``KeyboardInterrupt``."""
        q: queue.Queue[str] = queue.Queue(maxsize=1)
        _register_task_state("task-B", "tab-B", q)
        self.server.printer.subscribe_tab("task-B", "tab-B")
        stop, finished, outcome = self._start_waiter("task-B", q)

        stop.set()
        self.assertTrue(finished.wait(timeout=30.0), "the stop never woke the waiter")
        self.assertEqual(outcome, {"stopped": "yes"})

    def test_user_answer_command_wakes_waiter_from_owner_and_viewer_tab(self) -> None:
        """``userAnswer`` through ``_handle_command`` reaches the blocked waiter.

        The websocket layer's ``userAnswer`` command flows through
        ``AgentServer._handle_command`` (the entry point used by
        ``RemoteAccessServer._run_cmd`` for both WSS and UDS peers).
        The viewer tab owns no agent state of its own: the task's state
        holds the queue, found through the subscriber fallback.
        """
        for answer_tab in ("owner-E", "viewer-E"):
            with self.subTest(answer_tab=answer_tab):
                task_id = f"task-{answer_tab}"
                q: queue.Queue[str] = queue.Queue(maxsize=1)
                _register_task_state(task_id, "owner-E", q)
                self.server.printer.subscribe_tab(task_id, "owner-E")
                self.server.printer.subscribe_tab(task_id, "viewer-E")
                _stop, finished, outcome = self._start_waiter(task_id, q)

                self.server._handle_command(
                    {"type": "userAnswer", "tabId": answer_tab, "answer": answer_tab},
                )
                self.assertTrue(
                    finished.wait(timeout=30.0), "the userAnswer never woke the waiter",
                )
                self.assertEqual(outcome, {"answer": answer_tab})
                agent_state.agent_states.clear()


class TestUserAnswerSubscriberFallback(unittest.TestCase):
    """``_cmd_user_answer`` routes to the task's queue via subscriber graph."""

    def setUp(self) -> None:
        self.server = AgentServer()

    def tearDown(self) -> None:
        agent_state.agent_states.clear()

    def test_viewer_tab_answer_reaches_owner_queue(self) -> None:
        """An answer carrying a viewer tab id reaches the task's queue.

        The task launched from tab ``owner`` holds the queue on its
        agent state.  Viewer tab ``viewer`` is subscribed to the same
        task — the askUser broadcast was stamped with ``viewer`` and
        the frontend posts the userAnswer back with
        ``tabId="viewer"``.  Pre-fix the answer was dropped (the
        viewer owns no agent state); post-fix it lands on the task's
        queue.
        """
        owner_q: queue.Queue[str] = queue.Queue(maxsize=1)
        _register_task_state("task-X", "owner", owner_q)
        self.server.printer.subscribe_tab("task-X", "owner")
        self.server.printer.subscribe_tab("task-X", "viewer")

        self.server._cmd_user_answer({"tabId": "viewer", "answer": "from-viewer"})
        self.assertEqual(owner_q.get_nowait(), "from-viewer")

    def test_unknown_tab_with_no_co_subscriber_is_dropped(self) -> None:
        """An answer from an unrelated tab id is dropped silently."""
        self.server._cmd_user_answer({"tabId": "stranger", "answer": "noop"})

    def test_owner_tab_self_routing_still_works(self) -> None:
        """The common single-window case still uses the direct queue."""
        owner_q: queue.Queue[str] = queue.Queue(maxsize=1)
        _register_task_state("task-Y", "solo", owner_q)
        self.server.printer.subscribe_tab("task-Y", "solo")
        self.server._cmd_user_answer({"tabId": "solo", "answer": "direct"})
        self.assertEqual(owner_q.get_nowait(), "direct")


if __name__ == "__main__":
    unittest.main()
