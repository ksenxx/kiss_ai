# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shutdown must not return while a merge is still rewriting the repo.

The interactive "Auto-commit and merge" / "Discard" action arrives as a
forwarded command and runs in the event loop's default executor, not on
a task worker thread.  By the time the user clicks it the task is over,
so ``AgentState.task_thread`` is already ``None`` and the shutdown
sweep of in-flight *tasks* does not see it.  If the server's lifecycle
ends there, the merge keeps committing, checking out and merging after
the promised shutdown boundary — and on ``SIGTERM`` the failsafe kills
the process in the middle of it.

Everything here is real: a real ``RemoteAccessServer`` on a temporary
Unix socket and an ephemeral port with an isolated ``KISS_HOME``, a
real git repository with a real ``git worktree``, a real blocking
``pre-commit`` hook, the real command dispatcher running in the real
default executor, and the real ``stop_async`` lifecycle.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from kiss.core import user_config
from kiss.server import agent_state
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import (
    init_repo,
    redirect_persistence,
    restore_persistence,
    run_git,
)
from kiss.tests.server.parallel_agent_harness import OfflineFastModel
from kiss.tests.server.test_audit1016_server_printer_worktree_action_detached import (
    install_blocking_hook,
    pending_worktree_agent,
    release_hook,
)

_TAB = "merge-tab"
_TASK_ID = "task-merge-shutdown"
_MERGED_FILE = "merge-me.txt"


def _clear_registry() -> None:
    """Drop every state of the process-wide registry of runs."""
    with agent_state.STATE_LOCK:
        agent_state.agent_states.clear()


def _restore_env(name: str, value: str | None) -> None:
    """Put the environment variable *name* back to *value* (``None``: unset)."""
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def _restore_config_override(name: str, value: Path | None) -> None:
    """Put back the ``user_config`` override *name*; ``None`` leaves the path lazy."""
    if value is not None:
        setattr(user_config, name, value)
    elif name in vars(user_config):
        delattr(user_config, name)


class TestShutdownWaitsForInteractiveMerge(IsolatedAsyncioTestCase):
    """``stop_async`` waits for an interactive merge to finish."""

    async def asyncSetUp(self) -> None:
        """Stand up an isolated home, a repo with a dirty worktree, a server.

        Each cleanup is registered as its resource is taken (unittest
        skips asyncTearDown when the set-up fails), so they run in
        reverse: the hook is let go, the server stops, the registry is
        emptied, then the trimmed PATH, the database, the config,
        ``KISS_HOME`` and the directory come back.
        """
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(
            prefix="kiss-merge-shutdown-", ignore_cleanup_errors=True,
        )))
        self.home = self.tmp / ".kiss"
        self.home.mkdir(parents=True)
        self.repo = self.tmp / "repo"
        self._enter_isolated_home()
        init_repo(self.repo)
        self.hook_started = self.tmp / "hook-started"
        self.hook_release = self.tmp / "hook-release"
        # The merge's commit waits in the hook until the test releases it, so the
        # merge is provably still running when shutdown starts.
        install_blocking_hook(
            self.repo, self.tmp / "hooks", self.hook_started, self.hook_release,
        )
        self.offline = OfflineFastModel()
        self.offline.__enter__()
        self.addCleanup(self.offline.__exit__, None, None, None)
        self.addCleanup(_clear_registry)

        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            work_dir=str(self.repo),
            use_tunnel=False,
            local_endpoint_file=self.home / "test-sorcar-local.json",
            url_file=self.home / "remote_url.txt",
        )
        self.addAsyncCleanup(self.server.stop_async)
        self.addCleanup(release_hook, self.hook_release)
        await self.server.start_async()
        self.state = agent_state.AgentState(
            _TASK_ID, tab_id=_TAB, server_owned=True,
        )
        self.state.agent = pending_worktree_agent(
            self.repo, "kiss/wt-merge-shutdown", _MERGED_FILE,
        )
        agent_state.register(self.state)

    def _enter_isolated_home(self) -> None:
        """Redirect KISS_HOME, the history DB and the config file; register their restores."""
        for name in ("CONFIG_DIR", "CONFIG_PATH"):
            # The override in force (none: the lazy path) before KISS_HOME moves.
            self.addCleanup(_restore_config_override, name, vars(user_config).get(name))
        self.addCleanup(_restore_env, "KISS_HOME", os.environ.get("KISS_HOME"))
        os.environ["KISS_HOME"] = str(self.home)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmp))
        user_config.CONFIG_DIR = self.home  # type: ignore[attr-defined]
        user_config.CONFIG_PATH = self.home / "config.json"  # type: ignore[attr-defined]
        (self.home / "config.json").write_text(
            json.dumps({}),
            encoding="utf-8",
        )

    def _release_after_shutdown_starts(self) -> threading.Thread:
        """Release the hook once shutdown has begun, on its own thread."""

        def _worker() -> None:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if self.server._shutdown_initiated:
                    break
                time.sleep(0.01)
            # Give a shutdown that does NOT wait a real chance to run to
            # completion while the merge is still inside the hook.
            time.sleep(0.5)
            release_hook(self.hook_release)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return thread

    async def test_stop_async_waits_for_the_merge_it_started(self) -> None:
        """A merge in the executor finishes before shutdown returns."""
        merge_returned = threading.Event()
        command = {
            "type": "worktreeAction",
            "action": "merge",
            "tabId": _TAB,
            "workDir": str(self.repo),
        }

        def _merge() -> None:
            try:
                self.server._agent_server._handle_command(command)
            finally:
                merge_returned.set()

        loop = asyncio.get_running_loop()
        merge_future = loop.run_in_executor(None, _merge)

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not self.hook_started.exists():
            await asyncio.sleep(0.01)
        self.assertTrue(
            self.hook_started.exists(), "the merge never reached its commit",
        )

        releaser = self._release_after_shutdown_starts()
        await self.server.stop_async()

        self.assertTrue(
            merge_returned.is_set(),
            "stop_async returned while the interactive merge was still "
            "committing and merging the repository",
        )
        with agent_state.STATE_LOCK:
            self.assertFalse(self.state.is_merging)

        await merge_future
        releaser.join(timeout=30)
        merged = run_git(self.repo, "cat-file", "-e", f"HEAD:{_MERGED_FILE}")
        self.assertEqual(
            merged.returncode, 0,
            "the merge did not finish, so the user's work never landed",
        )


if __name__ == "__main__":  # pragma: no cover — manual runs
    unittest.main()
