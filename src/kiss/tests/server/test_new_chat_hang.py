# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test: running a task after newChat should not hang.

Root cause: task_done was broadcast from inside the try block of _run_task,
before the finally block that sends status:running:false.  The chat page
received task_done and enabled input, but its _isRunning flag stayed True
(only updated by 'status' events).  When the user sent a new task, the
page's submit handler silently dropped it because _isRunning was True.

Fix: Move task_done/task_stopped/task_error broadcasts to the end of the
finally block, right before status:running:false, so both arrive together
after all cleanup (merge view, file cache, etc.) is complete.

The tasks run a custom model registered in an isolated ``MY_MODELS.json``,
so the server admits them on any machine; the agent's run itself is
replaced, so its endpoint (a port that refuses every connection) is
never asked anything.
"""

import io
import shutil
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.models import model_info
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server._ntfy_emulator import unroutable_base_url
from kiss.tests.server.conftest import (
    init_repo,
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import override_attribute

_MODEL = "new-chat-hang-model"
"""The custom model the tasks are run with."""

_RUN_OWNER = cast(Any, SorcarAgent.__mro__[1])
"""The class whose ``run`` (the agent loop) the tests replace."""


class _ServerTestCase(unittest.TestCase):
    """A server on a scratch repo and history DB whose agent run each test chooses.

    The cleanups join every task thread the replaced run was entered
    on before the run, the registry, the database or the directory go.
    """

    def setUp(self) -> None:
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        self.repo = str(Path(root) / "repo")
        init_repo(self.repo)
        self.addCleanup(restore_persistence, redirect_persistence(root))
        override_attribute(self, model_info, "USER_MY_MODELS_PATH", Path(root) / "MY_MODELS.json")
        assert model_info.save_custom_model(_MODEL, endpoint=unroutable_base_url() + "/v1") is None
        self.addCleanup(model_info.delete_custom_model, _MODEL)
        self.addCleanup(agent_state.agent_states.clear)
        override_attribute(self, _RUN_OWNER, "run", _RUN_OWNER.run)
        self.server = self.make_server()
        self.workers: list[threading.Thread] = []
        self.entered = threading.Event()
        self.addCleanup(self._join_workers)

    def make_server(self) -> AgentServer:
        """Return the server under test; its broadcasts are kept in ``self.events``."""
        server, self.events = make_capturing_server()
        return server

    def use_run(self, body: Callable[[dict[str, Any]], str]) -> None:
        """Make the agent's run record its thread, then return ``body(kwargs)``."""
        workers, entered = self.workers, self.entered

        def run(self_agent: object, **kwargs: Any) -> str:
            workers.append(threading.current_thread())
            entered.set()
            return body(kwargs)

        _RUN_OWNER.run = run

    def run_task(self, prompt: str, **extra: Any) -> None:
        """Send a ``run`` of *prompt* in tab ``0`` and wait until the agent's run is entered."""
        self.entered.clear()
        self.server._handle_command({
            "type": "run", "prompt": prompt, "model": _MODEL,
            "workDir": self.repo, "tabId": "0", **extra,
        })
        assert self.entered.wait(timeout=60), f"the run of {prompt!r} was never entered"

    def _join_workers(self) -> None:
        """Join every task thread the run was entered on; fail on one that does not end."""
        for worker in self.workers:
            worker.join(timeout=60)
            assert not worker.is_alive(), f"task thread {worker.name} did not end"


def _succeed(kwargs: dict[str, Any]) -> str:
    """An agent run that succeeds at once."""
    return "success: true\nsummary: done\n"


def _stop(kwargs: dict[str, Any]) -> str:
    """An agent run the user stops."""
    raise KeyboardInterrupt("stopped")


class TestTaskEndEventOrdering(_ServerTestCase):
    """task_done/task_stopped must come after cleanup, right before status:false."""

    def _run_to_the_end(self, prompt: str) -> list[dict[str, Any]]:
        """Run *prompt* to its end; return the events broadcast meanwhile."""
        self.events.clear()
        self.run_task(prompt, useWorktree=False, autoCommit=True)
        self._join_workers()
        return list(self.events)

    def _assert_done_then_idle(self, events: list[dict[str, Any]]) -> None:
        """The run succeeded and its ``task_done`` is followed directly by ``running: false``.

        The ``tasks_updated`` after the status is the notice to whoever lists the
        task without having its tab; nothing else follows.
        """
        kinds = [(e.get("type"), e.get("running")) for e in events]
        done = kinds.index(("task_done", None))
        assert kinds[done + 1:] == [("status", False), ("tasks_updated", None)], kinds
        assert events[done].get("success") is True, events[done]

    def test_second_task_after_new_chat_completes(self) -> None:
        """Running a task after newChat should not hang."""
        self.use_run(_succeed)
        self._assert_done_then_idle(self._run_to_the_end("task 1"))
        self.server._handle_command({"type": "newChat", "tabId": "0"})
        self._assert_done_then_idle(self._run_to_the_end("task 2"))
        assert len(self.workers) == 2


class TestTaskEndEventPersistence(_ServerTestCase):
    """task_done/task_stopped/task_error events are persisted in the DB."""

    def test_task_stopped_persisted_in_db(self) -> None:
        """Stopped task persists task_stopped event in the events table."""
        self.use_run(_stop)
        self.run_task("test stop persist")
        self._join_workers()

        entries = th._load_history(limit=1)
        assert [e["task"] for e in entries] == ["test stop persist"]
        result = th._load_chat_events_by_task_id(str(entries[0]["id"]))
        assert result is not None
        events = result["events"]
        assert isinstance(events, list)
        types = [e.get("type") for e in events]
        assert "task_stopped" in types


class TestPeriodicEventFlush(_ServerTestCase):
    """Verify events are periodically flushed to DB during task execution."""

    def make_server(self) -> AgentServer:
        """A server whose printer records and persists the events (its output is discarded)."""
        override_attribute(self, sys, "stdout", io.StringIO())
        return AgentServer()

    def test_events_flushed_before_task_completes(self) -> None:
        """Partial events are saved to DB while task is still running."""
        resume = threading.Event()
        # Registered after setUp's join: the gate opens before the join.
        self.addCleanup(resume.set)

        def slow_run(kwargs: dict[str, Any]) -> str:
            printer = kwargs["printer"]
            printer.broadcast({"type": "text_delta", "text": "partial "})
            printer.broadcast({"type": "text_delta", "text": "output"})
            # Only a failing test leaves the gate shut this long; the
            # poll below gives up well before.
            resume.wait(timeout=300)
            return "success: true\nsummary: slow\n"

        self.use_run(slow_run)
        self.run_task("test periodic flush")
        # The periodic flush runs on a timer; poll for a save that
        # already carries the text_delta events instead of sleeping
        # a fixed 3 s, which a loaded machine (the whole suite in
        # parallel) can overrun.  The first save can land before
        # the agent thread has broadcast anything, so the entry's
        # mere existence is not enough.  The task itself stays
        # blocked on ``resume``, so any events seen here were
        # flushed BEFORE completion.
        types: list[object] = []
        deadline = time.monotonic() + 60
        while "text_delta" not in types and time.monotonic() < deadline:
            time.sleep(0.25)
            flush_entry = next(
                (e for e in th._load_history() if e["task"] == "test periodic flush"),
                None,
            )
            if flush_entry is None:
                continue
            result = th._load_chat_events_by_task_id(str(flush_entry["id"]))
            assert result is not None
            flush_events = result["events"]
            assert isinstance(flush_events, list)
            types = [e.get("type") for e in flush_events]
        assert "text_delta" in types, f"Expected text_delta in {types}"

        entry = next(
            (e for e in th._load_history() if e["task"] == "test periodic flush"),
            None,
        )
        assert entry is not None
        assert entry["result"] == "Agent Failed Abruptly"
        assert self.workers[0].is_alive(), "the task must still be running"


if __name__ == "__main__":
    unittest.main()
