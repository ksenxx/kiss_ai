# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 8 (group C): a stale worker's cleanup clobbers a new task.

BUG-TR8-5 — ``_run_task``'s outer ``finally`` used to re-resolve the
tab state BY TAB ID from the global registry at cleanup time and
unconditionally null its ``task_thread`` / ``stop_event`` /
``user_answer_queue`` / ``agent`` and clear ``pending_user_messages``.
The worker can spend a long time between the agent returning and that
``finally`` (autocommit git scans, merge-view preparation, persistence
— all real I/O), during which the tab's backend state can be disposed
(``closeTab`` while the task is wedged in cleanup) and a NEW state can
be registered for the SAME tab id by a reopened frontend tab that
immediately starts a NEW task.  A tab-id lookup in the stale worker's
``finally`` would then find the FRESH state object and destroy the new
task's plumbing mid-flight: its agent slot nulled (the new worker
crashes with ``'NoneType' object has no attribute 'run'``), its answer
queue and stop event dropped (the new task becomes unanswerable and
unstoppable), and its queued follow-up messages silently discarded.

The refactored ``_run_task`` resolves its cleanup target by the run's
own registry key (``cmd["_state_key"]``), so a state registered later
for the same tab must come through completely untouched.  This test
drives that scenario with real threads and the real ``AgentServer``
task pipeline: the first worker blocks inside its agent ``run``, a
fresh state for the same tab id is registered and armed for a new
task, then the stale worker is allowed to finish.  No mocks or patched
methods — the agent is a real ``ChatSorcarAgent`` subclass whose
``run`` blocks on a real event (the established pattern of the earlier
bug-hunt tests).
"""

from __future__ import annotations

import queue
import shutil
import tempfile
import threading
import unittest
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.tests.server.conftest import (
    init_repo,
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
)


class _BlockingAgent(ChatSorcarAgent):
    """Real agent whose ``run`` blocks until released, then cancels."""

    def __init__(self) -> None:
        super().__init__("Bughunt8 blocking agent")
        self.entered = threading.Event()
        self.release = threading.Event()
        self.released_by_test = False

    def run(self, **kwargs: Any) -> str:  # type: ignore[override]
        """Block inside the task until the test releases it."""
        self.entered.set()
        self.released_by_test = self.release.wait(timeout=30)
        raise KeyboardInterrupt("stopped by test")


class TestStaleWorkerFinallyClobbersNewTask(unittest.TestCase):
    """BUG-TR8-5: stale cleanup must not destroy a re-registered tab."""

    def setUp(self) -> None:
        agent_state.agent_states.clear()
        self.addCleanup(agent_state.agent_states.clear)
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-bh8c-stale-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        init_repo(self.tmpdir)
        # A loopback endpoint admits the run on any host, provider or not;
        # the blocking agent never calls it.
        standin = StandInModelServer(lambda _request: finish_response())
        self.addCleanup(standin.stop)
        self.model_config = standin.model_config
        self.server, _ = make_capturing_server()

    def test_stale_finally_leaves_fresh_tab_state_intact(self) -> None:
        tab_id = "bh8c-stale-tab"

        agent1 = _BlockingAgent()
        state1 = AgentState(
            "bh8c-stale-task-1",
            agent=agent1,
            tab_id=tab_id,
            server_owned=True,
            stop_event=threading.Event(),
        )
        state1.user_answer_queue = queue.Queue(maxsize=1)
        agent_state.register(state1)
        worker1 = threading.Thread(
            target=self.server._run_task,
            args=({
                "type": "run",
                "prompt": "task one",
                "model": STANDIN_MODEL,
                "modelConfig": self.model_config,
                "workDir": self.tmpdir,
                "tabId": tab_id,
                "_state_key": state1.task_id,
            },),
            daemon=True,
        )
        state1.task_thread = worker1
        agent2 = ChatSorcarAgent("Bughunt8 fresh agent")
        queue2: queue.Queue[str] = queue.Queue(maxsize=1)
        stop2 = threading.Event()
        # The new task's worker stand-in lives until the test ends.
        thread2 = threading.Thread(target=stop2.wait, daemon=True)
        try:
            worker1.start()
            thread2.start()
            assert agent1.entered.wait(timeout=30), "task 1 never started"

            # While worker1 is still inside its run (and therefore has its
            # whole cleanup ahead of it), the frontend closes and reopens
            # the tab: the old state is disposed and a FRESH state for the
            # SAME tab id is registered and armed for a new task, so a
            # by-tab lookup in the stale worker's cleanup would find it.
            with agent_state.STATE_LOCK:
                agent_state.unregister(state1.task_id, state1)
                state2 = AgentState(
                    "bh8c-fresh-task-2",
                    agent=agent2,
                    tab_id=tab_id,
                    server_owned=True,
                    stop_event=stop2,
                    task_thread=thread2,
                )
                state2.user_answer_queue = queue2
                state2.is_task_active = True
                state2.pending_user_messages.append("queued follow-up")
                agent_state.register(state2)
                self.assertIs(agent_state.find_by_tab(tab_id), state2)

            agent1.release.set()
            worker1.join(timeout=60)
            self.assertFalse(worker1.is_alive(), "stale worker never finished")
            self.assertTrue(
                agent1.released_by_test,
                "task 1's gate expired before the fresh state was registered",
            )
            self.assertTrue(thread2.is_alive(), "the fresh task's worker ended early")
            self.assertIs(agent_state.find_by_tab(tab_id), state2)
            self.assertIs(
                state2.agent,
                agent2,
                "BUG-TR8-5: the stale worker's finally nulled the NEW "
                "task's agent slot — the new worker would crash with "
                "'NoneType' object has no attribute 'run'",
            )
            self.assertIs(
                state2.task_thread,
                thread2,
                "BUG-TR8-5: the stale worker's finally cleared the NEW "
                "task's thread slot",
            )
            self.assertIs(
                state2.user_answer_queue,
                queue2,
                "BUG-TR8-5: the stale worker's finally dropped the NEW "
                "task's answer queue — its ask_user_question can never "
                "be answered",
            )
            self.assertIs(
                state2.stop_event,
                stop2,
                "BUG-TR8-5: the stale worker's finally dropped the NEW "
                "task's stop event — the task became unstoppable",
            )
            self.assertEqual(
                state2.pending_user_messages,
                ["queued follow-up"],
                "BUG-TR8-5: the stale worker's finally discarded the "
                "NEW task's queued follow-up messages",
            )
            self.assertTrue(
                state2.is_task_active,
                "BUG-TR8-5: the stale worker's finally flipped the NEW "
                "task's is_task_active flag while it is still running",
            )
            self.assertIs(
                agent_state.get("bh8c-fresh-task-2"),
                state2,
                "BUG-TR8-5: the stale worker's finally unregistered "
                "the NEW task's state",
            )
        finally:
            agent1.release.set()
            stop2.set()
            worker1.join(timeout=60)
            thread2.join(timeout=5)
        self.assertFalse(thread2.is_alive())


if __name__ == "__main__":
    unittest.main()
