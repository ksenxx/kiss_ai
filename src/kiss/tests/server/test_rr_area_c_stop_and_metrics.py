# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""C-R5 / C-R4 / C-R3: shared stop helper, liveness checks, one failure event.

* C-R5 — ``inject_keyboard_interrupt`` is the single shared
  ``PyThreadState_SetAsyncExc`` wrapper used by both the stop
  watchdog and shutdown; exercised here against a real thread.
* C-R4 — ``server.py``'s three inline ``task_thread is not None and
  is_alive()`` checks now use ``AgentState.thread_alive()``, which
  also counts the run-startup window (created-but-unstarted thread);
  exercised via ``_get_running_task_ids`` and
  ``_attach_viewer_to_running_chat`` with real registry states.
* C-R3 — the two duplicated failure-``result`` payload constructions
  were merged into ``_broadcast_failure_result``; a real failing run
  must still produce exactly ONE failure result event.

The rc>1 branch of ``inject_keyboard_interrupt`` (exception installed
in multiple interpreter states) cannot be reached without corrupting
interpreter internals, so it is intentionally untested.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.server.task_runner import inject_keyboard_interrupt
from kiss.tests.server.conftest import clear_agent_states, join_run_workers
from kiss.tests.server.parallel_agent_harness import (
    CapturePrinter,
    StandInModelServer,
    finish_response,
)

# A real SEA whose ``tools()`` raises.  The real run asks it for the
# toolset before its first model session, so the raise (a ``SeaError``,
# one of the two types ``SorcarAgent.run`` re-raises instead of
# stringifying) propagates out of the LLM-driven ``RelentlessAgent.run``
# and of the real ``ChatSorcarAgent.run``, after the task id is
# allocated, driving the task runner's per-subtask failure path.
_BROKEN_TOOLS_SEA = (
    "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
    "class Sea(BaseSea):\n"
    "    def tools(self, tools):\n"
    "        raise RuntimeError('area-C tools backend down')\n"
)


def _noop() -> None:
    """Target for never-started placeholder worker threads."""


def _finish_at_once(_request: dict[str, Any]) -> dict[str, Any]:
    """Answer every stand-in model request with a ``finish`` call."""
    return finish_response("ok")


class TestInjectKeyboardInterrupt(unittest.TestCase):
    """C-R5: the shared injection helper against real threads."""

    def test_injects_into_live_thread(self) -> None:
        """A live thread receives KeyboardInterrupt; rc == 1."""
        started = threading.Event()
        caught: list[BaseException] = []

        def victim() -> None:
            # Readiness is announced inside the catcher, and the thread
            # stays parked at short interruptible sleeps until it is hit.
            try:
                started.set()
                for _ in range(600):
                    time.sleep(0.05)
            except KeyboardInterrupt as ki:
                caught.append(ki)

        thread = threading.Thread(target=victim, daemon=True)
        thread.start()
        assert started.wait(timeout=10)
        tid = thread.ident
        assert tid is not None
        rc = inject_keyboard_interrupt(tid)
        assert rc == 1, f"expected one modified thread state, got {rc}"
        thread.join(timeout=30)
        assert not thread.is_alive()
        assert len(caught) == 1
        assert isinstance(caught[0], KeyboardInterrupt)

    def test_unknown_thread_returns_zero(self) -> None:
        """An id naming no live thread yields rc == 0 (nothing injected).

        A finished thread's ident may be recycled by another thread at
        any time, so the probe uses 0, which no CPython thread has.
        """
        assert inject_keyboard_interrupt(0) == 0


class TestThreadAliveSites(unittest.TestCase):
    """C-R4: the three server.py liveness sites via thread_alive()."""

    def setUp(self) -> None:
        self.server = AgentServer()
        self.addCleanup(clear_agent_states)

    def test_get_running_task_ids_counts_startup_window(self) -> None:
        """A created-but-unstarted worker counts as running."""
        starting = AgentState(
            "starting-task",
            tab_id="tab-a",
            server_owned=True,
            task_thread=threading.Thread(target=_noop, daemon=True),
        )
        finished = AgentState(
            "finished-task", tab_id="tab-b", server_owned=True,
        )
        agent_state.register(starting)
        agent_state.register(finished)
        running = self.server._get_running_task_ids()
        assert "starting-task" in running, (
            "BUG C-R4: a task in the run-startup window (thread "
            "installed, not yet started) was not counted as running"
        )
        assert "finished-task" not in running

    def test_reattach_finds_task_in_startup_window(self) -> None:
        """A history-resume click during the startup window attaches."""
        state = AgentState(
            "startup-task",
            chat_id="chat-r4",
            tab_id="tab-c",
            server_owned=True,
            task_thread=threading.Thread(target=_noop, daemon=True),
        )
        agent_state.register(state)
        # By task id.
        assert self.server._attach_viewer_to_running_chat(
            "", "viewer-1", task_id="startup-task",
        )[0] is not None, "BUG C-R4: startup-window task not reattachable by task id"
        # By chat id.
        assert self.server._attach_viewer_to_running_chat(
            "chat-r4", "viewer-2",
        )[0] is not None, "BUG C-R4: startup-window task not reattachable by chat id"
        with self.server.printer._lock:
            viewers = self.server.printer._subscribers.get(
                "startup-task", set(),
            )
        assert {"viewer-1", "viewer-2"} <= viewers

    def test_reattach_ignores_finished_task(self) -> None:
        """A state with no thread and no active flag is not live."""
        state = AgentState(
            "done-task", chat_id="chat-done", tab_id="tab-d",
            server_owned=True,
        )
        agent_state.register(state)
        assert self.server._attach_viewer_to_running_chat(
            "", "viewer-3", task_id="done-task",
        )[0] is None
        assert self.server._attach_viewer_to_running_chat(
            "chat-done", "viewer-4",
        )[0] is None


class TestSingleFailureResultBroadcast(unittest.TestCase):
    """C-R3: a failing run emits exactly one failure result event."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-rr-c-r3-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.standin = StandInModelServer(_finish_at_once)
        self.addCleanup(self.standin.stop)
        self.printer = CapturePrinter()
        self.server = AgentServer(printer=self.printer)
        self.addCleanup(clear_agent_states)

    def _run_and_collect_results(
        self, tab_id: str, extra_cmd: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        work_dir = str(Path(self.tmpdir) / f"wd-{tab_id}")
        Path(work_dir).mkdir()
        cmd: dict[str, Any] = {
            "type": "run",
            "prompt": "area-C failure-path task",
            "tabId": tab_id,
            "workDir": work_dir,
            "useWorktree": False,
            "autoCommit": False,
            "model": "claude-opus-4-6",
            "modelConfig": self.standin.model_config,
            "classifyTasks": False,
        }
        cmd.update(extra_cmd or {})
        earlier = set(threading.enumerate())
        self.server._cmd_run(cmd)
        # The worker may already have left its registry slot: join it by name.
        join_run_workers(earlier, timeout=60)
        return self.printer.events_of_type("result")

    def test_subtask_failure_emits_one_result(self) -> None:
        """Per-subtask failure path: one result event, full payload."""
        broken_script = Path(self.tmpdir) / "broken_tools_agent.py"
        broken_script.write_text(_BROKEN_TOOLS_SEA, encoding="utf-8")
        results = self._run_and_collect_results(
            "r3-tab", {"seaPath": str(broken_script)},
        )
        assert len(results) == 1, (
            f"expected exactly one terminal result event, got {results}"
        )
        result = results[0]
        assert result.get("success") is False
        assert "area-C tools backend down" in str(result.get("text"))
        # taskId-vs-tabId fallback: whichever key is present must
        # address this run.
        assert result.get("taskId") or result.get("tabId") == "r3-tab"
        for key in ("total_tokens", "cost", "step_count"):
            assert key in result, f"failure result lost field {key!r}"

    def test_outer_failure_emits_one_result(self) -> None:
        """Outer catch-all path (broken SEA, pre-loop failure)."""
        broken_script = Path(self.tmpdir) / "broken_agent.py"
        broken_script.write_text(
            "raise RuntimeError('broken SEA import')\n",
            encoding="utf-8",
        )
        results = self._run_and_collect_results(
            "r3-outer-tab", {"seaPath": str(broken_script)},
        )
        assert len(results) == 1, (
            f"expected exactly one terminal result event, got {results}"
        )
        result = results[0]
        assert result.get("success") is False
        assert "Task failed" in str(result.get("text"))
        # No task id was ever allocated on this path, so the event
        # must fall back to the launcher tab id.
        assert result.get("tabId") == "r3-outer-tab"
        for key in ("total_tokens", "cost", "step_count"):
            assert key in result, f"failure result lost field {key!r}"


if __name__ == "__main__":
    unittest.main()
