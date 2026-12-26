# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shutdown must wait for EVERY worktree mutation that claims ``is_merging``.

Concurrency audit (F3, reviewer R3 finding 7): ``_await_active_merges``
— the only consumer of ``AgentState.merge_thread`` — joins the threads
published there so ``stop_async`` / the SIGTERM ``finally`` do not
return while git is still rewriting the repository.  Only the direct
Merge/Discard click published its thread; the empty-worktree
auto-discard in ``_present_pending_worktree`` and the tab-close
worktree retirement both claimed ``is_merging`` WITHOUT a thread, so
the shutdown wait saw nothing and returned immediately.

The interleaving is forced for real with the per-repo ``repo_lock``:
a holder thread owns it so the mutation blocks inside its git section
with the claim already taken, and the shutdown wait is then started
and must still be blocked half a second later.  Real git, real
threads, no mocks.

The wait is that of the server that performs the mutation (P201-11):
the run was admitted by another server of the process, whose own
shutdown has nothing to wait for.
"""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    GitWorktree,
    GitWorktreeOps,
    repo_lock,
)
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.conftest import seed_worktree


class TestAwaitActiveMergesCoversAllClaims(unittest.TestCase):
    """Every worktree-mutating ``is_merging`` claim publishes its thread."""

    def setUp(self) -> None:
        agent_state.agent_states.clear()
        self.addCleanup(agent_state.agent_states.clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_dir = Path(tmp.name)
        self.repo = make_repo(self.tmp_dir / "repo", {"init.txt": "init\n"})
        # Constructed first: creating a RemoteAccessServer resets the
        # process-global agent-state registry populated below.
        self.remote = RemoteAccessServer(
            use_tunnel=False,
            work_dir=str(self.repo),
            url_file=self.tmp_dir / "remote-url.json",
            local_endpoint_file=self.tmp_dir / "sorcar-local.json",
        )
        # The server that admitted the run; the mutation goes through
        # the other one's agent server.
        self.admitter = RemoteAccessServer(
            use_tunnel=False,
            work_dir=str(self.repo),
            url_file=self.tmp_dir / "admitter-url.json",
            local_endpoint_file=self.tmp_dir / "admitter-local.json",
        )
        self.server: AgentServer = self.remote._agent_server
        self.state = AgentState(
            "task-a", agent=ChatSorcarAgent("Sorcar"),
            tab_id="a", server_owned=True,
        )
        self.state.admitted_by = self.admitter._agent_server._admission
        agent_state.register(self.state)
        # An EMPTY pending worktree: every path below picks "discard"
        # or "retire", each of which mutates git under repo_lock.
        branch = "kiss/wt-f3-claim"
        self.wt_dir = self.repo / ".kiss-worktrees" / "kiss_wt-f3-claim"
        self.assertTrue(GitWorktreeOps.create(self.repo, branch, self.wt_dir))
        GitWorktreeOps.save_original_branch(self.repo, branch, "main")
        seed_worktree(self.state.agent, GitWorktree(
            repo_root=self.repo, branch=branch, original_branch="main",
            wt_dir=self.wt_dir,
        ))

    def _assert_shutdown_waits_for(self, mutate: Callable[[], Any]) -> Any:
        """Run *mutate* behind a held ``repo_lock``; the shutdown wait must block.

        Returns *mutate*'s result once everything has been released.
        """
        # Held by the test thread itself (an RLock): the mutation blocks
        # on git until the ``finally`` below releases it.
        lock = repo_lock(self.repo)
        lock.acquire()
        results: list[Any] = []
        claimant = threading.Thread(
            target=lambda: results.append(mutate()), daemon=True,
        )
        # Whether the claim was still live when the shutdown wait returned.
        claim_live_at_return: list[bool] = []

        def shutdown_wait() -> None:
            self.remote._await_active_merges(timeout=30)
            with agent_state.STATE_LOCK:
                claim_live_at_return.append(self.state.merge_in_progress())

        waiter = threading.Thread(target=shutdown_wait, daemon=True)
        try:
            claimant.start()
            deadline = time.monotonic() + 5
            while not self.state.is_merging and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(self.state.is_merging, "mutation never claimed the tab")
            self.assertTrue(claimant.is_alive(), "mutation must be blocked on git")
            # The admitting server has no claim of its own to wait for:
            # it returns without logging a wait.
            with self.assertNoLogs("kiss.server.web_server", "WARNING"):
                self.admitter._await_active_merges(timeout=10)
            with self.assertLogs("kiss.server.web_server", "WARNING") as logs:
                waiter.start()
                deadline = time.monotonic() + 10
                while not logs.output and time.monotonic() < deadline:
                    time.sleep(0.01)
            self.assertIn("waiting up to", logs.output[0])
            # The claim cannot end while git is blocked: the wait goes on.
            self.assertTrue(
                waiter.is_alive(),
                "_await_active_merges returned while the worktree "
                "mutation was still rewriting the repository",
            )
        finally:
            lock.release()
            for thread in (claimant, waiter):
                if thread.ident is not None:
                    thread.join(timeout=20)
        self.assertFalse(claimant.is_alive(), "mutation hung after release")
        self.assertFalse(waiter.is_alive(), "shutdown wait hung after release")
        # The wait returned only once the mutation's claim had ended.
        self.assertEqual(claim_live_at_return, [False])
        self.assertFalse(self.wt_dir.exists(), "empty worktree must be gone")
        self.assertFalse(self.state.is_merging)
        self.assertIsNone(self.state.merge_thread)
        return results[0]

    def test_resumed_pending_worktree_auto_discard(self) -> None:
        self._assert_shutdown_waits_for(
            lambda: self.server._emit_pending_worktree("a"),
        )

    def test_deferred_tab_close_teardown(self) -> None:
        self.state.frontend_closed = True
        self._assert_shutdown_waits_for(
            lambda: self.server._dispose_if_closed("a"),
        )
        self.assertIsNone(agent_state.find_by_tab("a"), "state must be retired")

    def test_immediate_tab_close_teardown(self) -> None:
        self._assert_shutdown_waits_for(
            lambda: self.server._drop_tab_state("a"),
        )
        self.assertIsNone(agent_state.find_by_tab("a"), "state must be retired")

    def test_discard_pressed_on_the_page(self) -> None:
        result = self._assert_shutdown_waits_for(
            lambda: self.server._handle_worktree_action("discard", "a"),
        )
        self.assertTrue(result["success"], result)


if __name__ == "__main__":
    unittest.main()
