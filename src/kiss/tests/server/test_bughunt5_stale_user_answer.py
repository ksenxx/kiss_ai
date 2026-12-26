# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 5: stale duplicate answer poisons the next question (BUG-5E-3).

``_cmd_user_answer`` supports the multi-viewer case: every tab viewing
a running task renders the ``askUser`` modal, and ANY of them may
answer (``_resolve_user_answer_queue`` routes a viewer's answer to the
task-owner tab's queue).  But nothing closes the OTHER viewers' modals
once one viewer has answered, and ``_cmd_user_answer`` enqueues an
answer regardless of whether a question is currently pending.  So when
viewer A answers question 1 (consumed by the agent) and viewer B then
submits its still-open modal, B's answer sits in the ``maxsize=1``
queue — and the agent's NEXT ``ask_user_question`` returns B's stale
answer for question 1 instantly, without the user ever seeing
question 2.

Fix: ``_ask_user_question`` drains the answer queue immediately before
broadcasting the new question, so only answers submitted after the
question was asked can answer it.
"""

from __future__ import annotations

import queue
import threading
import unittest
from typing import Any

from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import clear_agent_states


class TestStaleUserAnswer(unittest.TestCase):
    """A late duplicate answer must not answer the next question."""

    def setUp(self) -> None:
        self.addCleanup(clear_agent_states)
        self.server = AgentServer()
        self.events: list[dict[str, Any]] = []
        self._events_changed = threading.Condition()
        self.server.printer.broadcast = self._record  # type: ignore[assignment]

        self.task_key = "4242"
        self.owner_tab = "owner-tab"
        self.viewer_tab = "viewer-tab"
        state = agent_state.AgentState(
            self.task_key,
            tab_id=self.owner_tab,
            server_owned=True,
            stop_event=threading.Event(),
            is_task_active=True,
        )
        state.user_answer_queue = queue.Queue(maxsize=1)
        agent_state.register(state)
        self.server.printer.subscribe_tab(self.task_key, self.owner_tab)
        self.server.printer.subscribe_tab(self.task_key, self.viewer_tab)
        self.state = state

    def _record(self, event: dict[str, Any]) -> None:
        with self._events_changed:
            self.events.append(event)
            self._events_changed.notify_all()

    def _stop_worker(self, worker: threading.Thread) -> None:
        """Stop an ask still waiting (a failed test), and require it to end."""
        assert self.state.stop_event is not None
        self.state.stop_event.set()
        worker.join(timeout=10)
        assert not worker.is_alive(), "the ask worker outlived its test"

    def _ask_on_worker(self, question: str) -> tuple[
        threading.Thread, list[str], threading.Event,
    ]:
        """Run ``_ask_user_question`` on a fake agent thread."""
        answers: list[str] = []
        done = threading.Event()
        stop_event = self.state.stop_event

        def worker() -> None:
            tl = self.server.printer._thread_local
            tl.task_id = self.task_key
            tl.stop_event = stop_event
            try:
                answers.append(self.server._ask_user_question(question))
            except KeyboardInterrupt:
                answers.append("<interrupted>")
            finally:
                done.set()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        # Runs before the registry is cleared (cleanups run last-in first).
        self.addCleanup(self._stop_worker, t)
        return t, answers, done

    def test_late_duplicate_answer_does_not_answer_next_question(
        self,
    ) -> None:
        t1, answers1, done1 = self._ask_on_worker("Q1: proceed?")
        self._wait_for_ask_user(count=1)
        self.server._cmd_user_answer({
            "type": "userAnswer", "tabId": self.owner_tab, "answer": "yes",
        })
        assert done1.wait(timeout=10)
        t1.join(timeout=10)
        assert answers1 == ["yes"]

        self.server._cmd_user_answer({
            "type": "userAnswer", "tabId": self.viewer_tab,
            "answer": "stale-answer-for-Q1",
        })

        t2, answers2, done2 = self._ask_on_worker("Q2: which file?")
        self._wait_for_ask_user(count=2)
        self.server._cmd_user_answer({
            "type": "userAnswer", "tabId": self.owner_tab,
            "answer": "fresh-answer-for-Q2",
        })
        assert done2.wait(timeout=10)
        t2.join(timeout=10)
        assert answers2 == ["fresh-answer-for-Q2"], (
            "BUG: ask_user_question returned the stale multi-viewer answer "
            f"submitted for the PREVIOUS question (got {answers2!r})"
        )

    def _wait_for_ask_user(self, count: int) -> None:
        """Block until *count* askUser events have been broadcast."""
        with self._events_changed:
            seen = self._events_changed.wait_for(
                lambda: len([e for e in self.events if e.get("type") == "askUser"]) >= count,
                timeout=10,
            )
        assert seen, f"askUser #{count} never broadcast"


if __name__ == "__main__":
    unittest.main()
