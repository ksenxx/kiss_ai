# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""F9: a SIGTERM shutdown waits one grace period per worker and merge, not two.

``_shutdown_on_sigterm`` runs :meth:`RemoteAccessServer._stop_active_agent_tasks`
(12 s) and :meth:`RemoteAccessServer._await_active_merges` (30 s), and
``start()``'s ``finally`` runs both again.  A worker wedged in
uninterruptible code, or a merge stuck in git, used to cost both
timeouts (up to 84 s) before the process exited.  These tests drive
the two helpers twice over a real registry entry and a real thread
and check that the second call returns at once.  The listeners stay
open during those waits: the last test presses Git Commit on a real
daemon in the middle of one.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import signal
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from unittest import TestCase

from websockets.asyncio.client import connect

from kiss.core.user_config import save_config
from kiss.server import agent_state
from kiss.tests.server.conftest import find_free_port, no_verify_ssl, run_git_checked
from kiss.tests.server.test_blocking_start_releases_port import (
    _make_server,
    _run_start,
    _wait_until_up,
)

# A second call that waited again would last this long; one that returns
# at once ends far below NOT_AGAIN however long the test thread is descheduled.
SECOND_TIMEOUT = 30.0
NOT_AGAIN = 10.0


def _make_remote_server(tmp: str) -> Any:
    """Build a :class:`RemoteAccessServer` with no tunnel or sockets bound, its files in *tmp*."""
    from kiss.server.web_server import RemoteAccessServer

    return RemoteAccessServer(
        use_tunnel=False,
        url_file=os.path.join(tmp, "url.json"),
        local_endpoint_file=os.path.join(tmp, "sorcar-local.json"),
    )


async def _press_git_commit(port: int, token: str, repo: Path) -> None:
    """Press Git Commit for *repo* as a local client; return once the daemon has taken it.

    One 20 s deadline (below the shutdown's 30 s merge grace) covers the
    whole exchange: unrelated frames do not restart it.
    """
    async with asyncio.timeout(20):
        async with connect(f"wss://127.0.0.1:{port}/ws", ssl=no_verify_ssl()) as ws:
            for frame in (
                {"type": "auth", "token": token},
                {"type": "autocommitAction", "tabId": "f9-fence-tab", "workDir": str(repo)},
                {"type": "ping"},  # answered once the command before it was taken
            ):
                await ws.send(json.dumps(frame))
            while json.loads(await ws.recv()).get("type") != "pong":
                pass


class TestShutdownSingleGrace(TestCase):
    """The second sweep of one shutdown does not wait again."""

    def _tmp(self) -> str:
        return self.enterContext(
            tempfile.TemporaryDirectory(prefix="kiss-f9-", ignore_cleanup_errors=True),
        )

    def test_stop_active_agent_tasks_waits_once_per_worker(self) -> None:
        """A worker that survived its grace period is skipped by the next sweep."""
        remote = _make_remote_server(self._tmp())
        cleanup = threading.Event()
        started = threading.Event()

        def _uninterruptible_worker() -> None:
            # started.set() and the whole wait are inside the handler: the
            # shutdown's KeyboardInterrupt can land as soon as the sweep
            # wakes, even on the return of Event.set.
            while True:
                try:
                    started.set()
                    while not cleanup.is_set():
                        time.sleep(0.02)
                    return
                except KeyboardInterrupt:
                    pass

        state = agent_state.AgentState(
            "f9-single-grace-task",
            chat_id="f9-single-grace-chat",
            tab_id="f9-single-grace-tab",
            server_owned=True,
            stop_event=threading.Event(),
            is_task_active=True,
        )
        state.user_answer_queue = queue.Queue()
        worker = threading.Thread(target=_uninterruptible_worker, daemon=True)
        state.task_thread = worker
        agent_state.register(state)
        worker.start()
        try:
            self.assertTrue(started.wait(10), "the worker never started")
            start = time.monotonic()
            remote._stop_active_agent_tasks(timeout=0.5)
            first = time.monotonic() - start
            self.assertGreaterEqual(first, 0.4, "first sweep must wait its grace period")
            self.assertTrue(worker.is_alive())
            self.assertTrue(state.interrupted_by_shutdown)

            start = time.monotonic()
            remote._stop_active_agent_tasks(timeout=SECOND_TIMEOUT)
            second = time.monotonic() - start
            self.assertLess(
                second, NOT_AGAIN,
                f"second sweep waited again ({second:.2f}s) for a worker "
                "the first sweep already gave up on",
            )
            self.assertTrue(worker.is_alive(), "the second sweep must face the stuck worker")
        finally:
            cleanup.set()
            worker.join(timeout=10)
            agent_state.unregister(state.task_id, state)
        self.assertFalse(worker.is_alive(), "the worker outlived the test")

    def test_await_active_merges_waits_once_per_merge(self) -> None:
        """A merge claim that outlived its grace period is not waited for again."""
        remote = _make_remote_server(self._tmp())
        release = threading.Event()

        def _stuck_merge() -> None:
            release.wait(120)

        state = agent_state.AgentState(
            "f9-single-grace-merge-task",
            chat_id="f9-single-grace-merge-chat",
            tab_id="f9-single-grace-merge-tab",
            server_owned=True,
        )
        merger = threading.Thread(target=_stuck_merge, daemon=True)
        state.is_merging = True
        state.merge_thread = merger
        agent_state.register(state)
        merger.start()
        try:
            start = time.monotonic()
            remote._await_active_merges(timeout=0.5)
            first = time.monotonic() - start
            self.assertGreaterEqual(first, 0.4, "first wait must last its grace period")
            self.assertTrue(state.merge_in_progress())

            start = time.monotonic()
            remote._await_active_merges(timeout=SECOND_TIMEOUT)
            second = time.monotonic() - start
            self.assertLess(
                second, NOT_AGAIN,
                f"second wait lasted {second:.2f}s for a merge the first "
                "wait already gave up on",
            )
            # P201-11: the registry is the process's.  The same claim, now
            # one another server admitted, is that server's to wait for.
            other = _make_remote_server(self._tmp())
            state.admitted_by = remote._agent_server._admission
            start = time.monotonic()
            other._await_active_merges(timeout=SECOND_TIMEOUT)
            self.assertTrue(state.merge_in_progress())
            self.assertLess(
                time.monotonic() - start, NOT_AGAIN,
                "a server waited for a merge another server of the process admitted",
            )
            self.assertNotIn(state.tab_id, other._merges_given_up)
        finally:
            release.set()
            merger.join(timeout=10)
            state.is_merging = False
            state.merge_thread = None
            agent_state.unregister(state.task_id, state)
        self.assertFalse(merger.is_alive(), "the merge thread outlived the test")

    def test_git_commit_pressed_during_the_merge_wait_is_not_started(self) -> None:
        """P201-17: once SIGTERM is handled, a Git Commit press leaves the repository alone.

        The daemon keeps answering while its shutdown waits for a merge
        in flight; a press taken during that wait staged and committed
        behind the shutdown's back.
        """
        save_config({"remote_password": ""})
        tmp = Path(self._tmp())
        repo = tmp / "repo"
        repo.mkdir()
        run_git_checked(repo, "init", "-q")
        (repo / "new.txt").write_text("x\n")
        server = _make_server(tmp, "daemon", find_free_port())
        start_errors: list[BaseException] = []
        thread = threading.Thread(target=_run_start, args=(server, start_errors), daemon=True)
        thread.start()
        _wait_until_up(server, thread, start_errors)
        release = threading.Event()
        state = agent_state.AgentState(
            "f9-fence-task", chat_id="f9-fence-chat", tab_id="f9-fence-merge-tab",
            server_owned=True,
        )
        merger = threading.Thread(target=release.wait, args=(60,), daemon=True)
        state.is_merging = True
        state.merge_thread = merger
        agent_state.register(state)
        merger.start()
        try:
            # On the loop's thread, where a delivered signal's handler runs.
            assert server._loop is not None
            server._loop.call_soon_threadsafe(server._handle_shutdown_signal, int(signal.SIGTERM))
            deadline = time.monotonic() + 20
            while not server._agent_server._shutdown_stopping and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(server._agent_server._shutdown_stopping, "the shutdown never began")
            asyncio.run(_press_git_commit(server.port, server.local_token, repo))
            agent = server._agent_server
            with agent._state_lock:
                started = "f9-fence-tab" in agent._autocommit_tabs
            self.assertFalse(started, "a Git Commit started during the shutdown")
            status = run_git_checked(repo, "status", "--porcelain")
            self.assertEqual(status, "?? new.txt\n", "the press reached the repository")
        finally:
            # A press wrongly admitted gets a bounded wait before the
            # repository is removed under it.
            deadline = time.monotonic() + 30
            while (
                "f9-fence-tab" in server._agent_server._autocommit_tabs
                and time.monotonic() < deadline
            ):
                time.sleep(0.05)
            release.set()
            merger.join(timeout=5)
            state.is_merging = False
            state.merge_thread = None
            agent_state.unregister(state.task_id, state)
            thread.join(timeout=60)
        self.assertFalse(thread.is_alive(), "the daemon outlived the merge its shutdown waited for")
        self.assertEqual(start_errors, [])
