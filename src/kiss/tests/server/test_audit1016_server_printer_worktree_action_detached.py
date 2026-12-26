# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A ``worktreeAction`` must not stall the connection's other commands.

Each WebSocket connection's commands are dispatched one after another
(``RemoteAccessServer._ws_handler`` awaits every dispatch before it
reads the next frame; ``ServerApi.ping`` relies on that order).  A
worktree merge generates its commit message with an LLM call and may
run the merge-conflict SEA for minutes, so when the ``worktreeAction``
ran inline every later command of the same browser window — a ``stop``
of another tab's task, a ``submit``, the transport's ``ping`` — waited
behind it.  ``ServerApi.worktree_action`` now runs the backend command
as a background task, like ``getAppsStatus`` / ``getMachines``.

Everything here is real: a real ``RemoteAccessServer`` on an ephemeral
port with an isolated ``KISS_HOME``, a real git repository with a real
``git worktree``, a real blocking ``pre-commit`` hook that holds the
merge's commit until the test releases it, and a real WebSocket
client.  The hook is how the test knows the merge is still running when
the ``pong`` arrives.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps
from kiss.server import agent_state
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.conftest import find_free_port, no_verify_ssl, run_git, run_git_checked
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome, OfflineFastModel

_TAB = "detached-merge-tab"
_TASK_ID = "task-detached-merge"
_MERGED_FILE = "merge-me.txt"

#: Blocks the commit the merge makes until the release file appears.
#: The 20 s cap keeps a failing test from wedging the suite.
_HOOK = """#!/bin/sh
touch "$1"
i=0
while [ ! -f "$2" ] && [ $i -lt 400 ]; do
  sleep 0.05
  i=$((i+1))
done
exit 0
"""


def install_blocking_hook(repo: Path, hooks: Path, started: Path, release: Path) -> None:
    """Install in *hooks* a real ``pre-commit`` hook that blocks a commit of *repo*.

    The hook creates *started*, then waits until *release* exists.  The
    repository's own ``core.hooksPath`` names *hooks*, so a
    ``core.hooksPath`` of the user's global configuration does not send
    git to other hooks, and the paths are quoted for the shell.
    """
    hooks.mkdir()
    run_git_checked(repo, "config", "core.hooksPath", str(hooks))
    block = hooks / "block.sh"
    block.write_text(_HOOK, encoding="utf-8")
    script = hooks / "pre-commit"
    command = shlex.join([str(block), str(started), str(release)])
    script.write_text(f"#!/bin/sh\nexec {command}\n", encoding="utf-8")
    script.chmod(0o755)
    block.chmod(0o755)


def release_hook(release: Path) -> None:
    """Let the hook of :func:`install_blocking_hook` that waits for *release* proceed."""
    try:
        release.write_text("go", encoding="utf-8")
    except OSError:  # pragma: no cover — temp tree already removed
        pass


def pending_worktree_agent(repo: Path, branch: str, filename: str) -> ChatSorcarAgent:
    """Return an agent holding a real worktree of *repo* on *branch*, *filename* uncommitted."""
    wt_dir = repo / ".kiss-worktrees" / branch.replace("/", "_")
    assert GitWorktreeOps.create(repo, branch, wt_dir)
    assert GitWorktreeOps.save_original_branch(repo, branch, "main")
    (wt_dir / filename).write_text("agent work\n", encoding="utf-8")
    agent = ChatSorcarAgent("Sorcar")
    seed_worktree(agent, GitWorktree(
        repo_root=repo,
        branch=branch,
        original_branch="main",
        wt_dir=wt_dir,
    ))
    return agent


class TestWorktreeActionDetached(IsolatedAsyncioTestCase):
    """A ``ping`` sent after a merge is answered while the merge still runs."""

    async def asyncSetUp(self) -> None:
        """Stand up an isolated home, a repo with a dirty worktree, a server.

        Each undo is registered as soon as what it undoes exists, so a
        setup that fails half-way still restores the process: the cleanups
        run in reverse, releasing the hook, stopping the server, restoring
        the credentials and then the home (which also empties the agent
        registry).
        """
        isolated = IsolatedKissHome(prefix="kiss-merge-detached-")
        self.addCleanup(isolated.cleanup)
        isolated.write_config()
        self.home = isolated.kiss_home
        self.repo = isolated.repo
        self.hook_started = isolated.tmpdir / "hook-started"
        self.hook_release = isolated.tmpdir / "hook-release"
        offline = OfflineFastModel()
        offline.__enter__()
        self.addCleanup(offline.__exit__, None, None, None)
        install_blocking_hook(
            self.repo, isolated.tmpdir / "hooks", self.hook_started, self.hook_release,
        )

        self.port = find_free_port()
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            work_dir=str(self.repo),
            use_tunnel=False,
            local_endpoint_file=self.home / "test-sorcar-local.json",
            url_file=self.home / "remote_url.txt",
        )
        self.addAsyncCleanup(self.server.stop_async)
        # Registered after the stop so it runs before it: shutdown waits
        # for an active merge, which the blocked hook would hold.
        self.addCleanup(release_hook, self.hook_release)
        await self.server.start_async()
        self.state = agent_state.AgentState(
            _TASK_ID, tab_id=_TAB, server_owned=True,
        )
        self.state.agent = pending_worktree_agent(self.repo, "kiss/wt-merge-detached", _MERGED_FILE)
        agent_state.register(self.state)

    @staticmethod
    async def _recv_type(ws: Any, wanted: str, timeout: float) -> dict[str, Any] | None:
        """Read frames until one of type *wanted* arrives, or *timeout* passes."""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except TimeoutError:
                return None
            event: dict[str, Any] = json.loads(raw)
            if event.get("type") == wanted:
                return event

    async def test_ping_is_answered_while_the_merge_runs(self) -> None:
        """A ``ping`` queued behind a merge gets its ``pong`` before the merge ends."""
        async with connect(f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl()) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            await asyncio.wait_for(ws.recv(), timeout=5)

            await ws.send(json.dumps({
                "type": "worktreeAction",
                "action": "merge",
                "tabId": _TAB,
                "workDir": str(self.repo),
            }))
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and not self.hook_started.exists():
                await asyncio.sleep(0.01)
            self.assertTrue(
                self.hook_started.exists(), "the merge never reached its commit",
            )

            await ws.send(json.dumps({"type": "ping"}))
            pong = await self._recv_type(ws, "pong", timeout=5)
            with agent_state.STATE_LOCK:
                still_merging = self.state.is_merging
            self.assertIsNotNone(
                pong,
                "the ping was held up behind the running merge: the "
                "connection's command channel is stalled by worktreeAction",
            )
            self.assertFalse(self.hook_release.exists())
            self.assertTrue(still_merging, "the merge finished before the pong")

            release_hook(self.hook_release)
            result = await self._recv_type(ws, "worktree_result", timeout=60)
            self.assertIsNotNone(result, "the merge never reported its result")
            assert result is not None
            self.assertTrue(result.get("success"), result)
            self.assertEqual(result.get("tabId"), _TAB)

        merged = run_git(self.repo, "cat-file", "-e", f"HEAD:{_MERGED_FILE}")
        self.assertEqual(merged.returncode, 0, "the merged file never landed on main")
        with agent_state.STATE_LOCK:
            self.assertFalse(self.state.is_merging)

    async def test_shutdown_returns_as_soon_as_the_merge_completes(self) -> None:
        """``stop_async`` waits for the merge itself, not for the executor worker.

        The detached merge runs on a thread of the event loop's default
        executor, which is pooled and stays alive after the merge.
        Shutdown used to ``join`` that thread and so waited the whole
        30 s grace period although the repository had been merged
        within a second.  It must return promptly once the merge's
        claim is released.
        """
        async with connect(f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl()) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            await asyncio.wait_for(ws.recv(), timeout=5)
            await ws.send(json.dumps({
                "type": "worktreeAction",
                "action": "merge",
                "tabId": _TAB,
                "workDir": str(self.repo),
            }))
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and not self.hook_started.exists():
                await asyncio.sleep(0.01)
            self.assertTrue(
                self.hook_started.exists(), "the merge never reached its commit",
            )
            with agent_state.STATE_LOCK:
                self.assertTrue(self.state.is_merging)

            started = time.monotonic()
            stopping = asyncio.ensure_future(self.server.stop_async())
            await asyncio.sleep(0.5)
            self.assertFalse(stopping.done(), "shutdown returned mid-merge")
            release_hook(self.hook_release)
            await asyncio.wait_for(stopping, timeout=20)
            elapsed = time.monotonic() - started

        # Half the 30 s grace: the regression runs the grace out, while
        # the merge's remaining git commands (commit, merge, worktree
        # removal) have taken 5.3 s on a loaded Windows box.
        self.assertLess(
            elapsed, 15.0,
            f"stop_async took {elapsed:.1f}s: it waited for the pooled executor "
            "worker instead of the merge operation",
        )
        with agent_state.STATE_LOCK:
            self.assertFalse(self.state.is_merging)
        merged = run_git(self.repo, "cat-file", "-e", f"HEAD:{_MERGED_FILE}")
        self.assertEqual(merged.returncode, 0, "shutdown cut the merge short")


if __name__ == "__main__":
    unittest.main()
