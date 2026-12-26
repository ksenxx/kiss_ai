# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Concurrent ``run`` and ``closeTab`` must converge (review finding 4).

``_cmd_run`` registers its worker state under ``STATE_LOCK``, releases
the lock, and only later publishes the tab with
``_registry_update_tab(..., create=True)``.  A ``closeTab`` dispatched
on another connection could land in that window: it removed the
canonical tab, found the unstarted worker busy (a created-but-not-yet-
started thread counts as alive), marked the state
``frontend_closed = True``, and deferred disposal — then the run's
publication resurrected the tab, which nothing ever removed again,
while ``_dispose_if_closed`` retired the run's backend state at task
end.  Final state: the registry (and every client UI) showed an open
tab whose backend was gone — matching NEITHER serial order.

The fix has two halves that together make every interleaving converge
on the ``run → closeTab`` serial outcome (tab closed; the already-
admitted task still runs to completion, exactly like a close during a
started run):

* ``_close_tab`` sets ``frontend_closed`` BEFORE its registry removal
  (mark-then-remove);
* ``_cmd_run`` re-checks the flag right AFTER its registry publication
  and undoes the recreate when it is up (recreate-then-recheck).

The pre-fix interleaving was confirmed by temporarily inserting a
<0.1s sleep between ``_cmd_run``'s state registration and its registry
publication and closing the tab inside that window (sleep removed
again).  The permanent tests below reproduce the race two ways — a
deterministic schedule that parks the run inside its publication
broadcast, and a brute-force concurrency sweep of the whole window —
and assert the open/closed convergence invariant.  Real
:class:`AgentServer`, real threads, real tab registry; only the
agent's LLM run is replaced by a deterministic function (no mocks).
"""

from __future__ import annotations

import functools
import threading
import time
import unittest

from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import run_workers
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_review2_stale_run_undo import (
    StateLockRequest,
    _Base,
    _park_publication,
    _ServerCase,
)


class _RunCloseCase(_Base):
    """:class:`_Base` plus the open/closed convergence check."""

    def _assert_consistent(self, tab_id: str) -> None:
        """The convergence invariant: registry and backend state agree.

        After the run finished and the close returned, either serial
        order is legal — ``closeTab → run`` leaves the tab open with a
        live idle state, ``run → closeTab`` leaves the tab closed with
        the state disposed.  The pre-fix bug produced the mixed state:
        tab present in the registry, backend state gone.
        """
        with agent_state.STATE_LOCK:
            state = agent_state.find_by_tab(tab_id)
        has_tab = self.server.tab_registry.has_tab(tab_id)
        state_alive = state is not None and not state.frontend_closed
        self.assertEqual(
            has_tab, state_alive,
            f"mixed open/closed outcome on {tab_id}: registry has_tab="
            f"{has_tab}, state={'alive' if state is not None else 'gone'}"
            f"{'' if state is None else f' frontend_closed={state.frontend_closed}'}",
        )


class TestCloseDuringRunPublication(_RunCloseCase):
    """Deterministic schedule: close lands inside the publication."""

    def test_close_during_publication_leaves_tab_closed(self) -> None:
        """Park the run inside its ``tabs_state`` publication broadcast,
        close the tab from the test thread, release, and require the
        run→closeTab serial outcome: tab closed, task ran, state
        retired by the task's own cleanup."""
        tab_id = "tab-close-mid-publish"
        runner_holder: list[threading.Thread] = []
        publish_entered, release = threading.Event(), self._gate()
        self.enterContext(Pause(
            JsonPrinter.broadcast.__code__,
            functools.partial(_park_publication, runner_holder, publish_entered, release),
        ))
        runner = self._run_thread(tab_id)
        runner_holder.append(runner)
        runner.start()
        self.assertTrue(
            publish_entered.wait(timeout=10),
            "run never reached its registry publication",
        )
        # The run has recreated/created the tab and registered its
        # unstarted worker; the close lands NOW.  It defers disposal
        # (the pre-start worker is busy) and returns; it must never
        # block on the parked broadcast.
        self._join(self._start(self.server._close_tab, tab_id), "closeTab", timeout=10)
        release.set()
        self._join(runner, "run dispatch")
        self._join_task_workers()
        self.assertFalse(self.server.tab_registry.has_tab(tab_id))
        with agent_state.STATE_LOCK:
            self.assertIsNone(agent_state.find_by_tab(tab_id), "the closed tab was never retired")

    def test_close_of_unknown_tab_is_a_quiet_noop(self) -> None:
        """Closing a tab with no registry entry and no state is safe."""
        self.server._close_tab("tab-never-existed")
        self.assertFalse(self.server.tab_registry.has_tab("tab-never-existed"))


class TestRunVsCloseSweep(_RunCloseCase):
    """Brute-force sweep of the registration→publication window."""

    def test_concurrent_run_and_close_always_converge(self) -> None:
        """Race ``run`` against ``closeTab`` across the whole submit
        window; every iteration must end registry-consistent.  Pre-fix
        the close sometimes hit the pre-publication window and left an
        open registry tab with a disposed backend state."""
        for i in range(60):
            tab_id = f"tab-sweep-{i}"
            self.server.tab_registry.open_tab(tab_id, "sweep", self.work_dir)
            start = threading.Barrier(2)

            def do_run(tab: str = tab_id) -> None:
                start.wait(timeout=10)
                self.server._cmd_run(self._run_cmd(tab))

            def do_close(tab: str = tab_id, jitter: int = i) -> None:
                start.wait(timeout=10)
                # Sweep the window: the racy region is microseconds
                # wide, so stagger the close a little further into the
                # submit path on each iteration.
                time.sleep((jitter % 20) * 0.0002)
                self.server._close_tab(tab)

            self.assertEqual(run_workers([do_run, do_close], timeout=20), [])
            self._join_task_workers()
            self._assert_consistent(tab_id)


class TestReadySyncVsClose(_ServerCase):
    """A ``ready`` tab sync racing a ``closeTab`` leaves the closed tab no chat view.

    ``ready_tab_sync`` gives every chat-bound tab of the registry its
    chat view.  It read the bound tabs before it took ``STATE_LOCK``,
    so a close that ran in between (row removed, view dropped) was
    followed by the sync putting the view back.  The closed tab then
    counted as a viewer of the chat: every later run of the chat was
    streamed to it too, and nothing dropped the view again.
    """

    def test_close_between_registry_read_and_view_write_leaves_no_view(self) -> None:
        """The sync is held at ``STATE_LOCK`` while the tab closes; it must not restore the view."""
        server = self.server
        # A first client's ``ready`` seeds the empty registry with its chat tab.
        bound, adopted = server.ready_tab_sync([{"tabId": "tab-1", "chatId": "chat-1"}])
        self.assertTrue(adopted)
        self.assertEqual(bound, [("tab-1", "chat-1", "")])
        request = StateLockRequest(AgentServer.ready_tab_sync.__code__)
        with agent_state.STATE_LOCK:
            sync = self._start(request.run, server.ready_tab_sync, [])
            # Whatever the sync reads before it takes the lock is read
            # once it asks for the lock, held here.
            self.assertTrue(request.reached.wait(30), "the sync never asked for STATE_LOCK")
            server._close_tab("tab-1")
        self._join(sync, "ready sync", timeout=20)
        self.assertFalse(server.tab_registry.has_tab("tab-1"))
        with agent_state.STATE_LOCK:
            self.assertEqual(server._chat_viewer_tabs_locked("chat-1", ""), [])


if __name__ == "__main__":
    unittest.main()
