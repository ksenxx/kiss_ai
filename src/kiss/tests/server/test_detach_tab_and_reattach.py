# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests: closing a chat tab does NOT stop a running agent
task, and resuming a still-running task from history subscribes the
newly opened tab to the live agent's stream so events flow there
dynamically — without stealing the stream from the original client.

Spec
----
1. When the frontend sends ``closeTab`` for a tab whose backend agent
   is still running a task, the backend must **not** kill the task —
   the agent must keep running to completion.

2. When the user clicks a still-running task in the task history panel
   and the chat tab for it is not open (or is open in a different
   web client), the frontend allocates a new ``tabId`` and sends
   ``resumeSession``.  The backend must:

   a. Load and broadcast the persisted ``task_events`` for the chat
      (so the new tab shows the work-so-far history).

   b. Detect that an agent is still running for ``chat_id`` under
      some *other* tab id and subscribe the new tab id to that
      agent's event stream via
      :meth:`JsonPrinter.subscribe_tab` so every subsequent
      broadcast is duplicated with ``tabId=new_id``.  The source
      ``AgentState`` is NOT moved — both the original tab id and the
      new tab id receive the stream, supporting multiple concurrent
      viewers of the same running task.

   c. Broadcast ``{"type": "status", "running": True, "tabId": new_id}``
      so the new tab shows the running spinner immediately.

3. Resuming a *finished* task (no live thread) must NOT subscribe —
   it should just load history into the new tab.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import (
    clear_agent_states,
    redirect_persistence,
    restore_persistence,
)


def _make_server() -> tuple[AgentServer, list[dict[str, Any]]]:
    """Create an AgentServer whose events (one copy per subscribed tab) go to a list."""
    printer = MemoryPrinter()
    return AgentServer(printer=printer), printer.emitted


class _HeldRun:
    """A fake task run on a tab: it emits "pre", holds until released, emits "post", ends.

    Its thread sets the printer's thread-local task id as the real
    ``_run_task`` does, so its broadcasts fan out to every tab
    subscribed to the task.  Used as a context manager: leaving the
    block releases the run and joins it, so no run outlives its test.
    A run never released within 10 s fails (in :attr:`errors`) and
    stays active; one that was stopped meanwhile is noted in
    :attr:`stopped`.
    """

    def __init__(
        self, server: AgentServer, tab_id: str, chat_id: str, task_id: str = "",
    ) -> None:
        self.task_key = task_id or tab_id
        self.stop_event = threading.Event()
        self.state = AgentState(
            self.task_key,
            agent=ChatSorcarAgent("Sorcar"),
            chat_id=chat_id,
            tab_id=tab_id,
            server_owned=True,
            stop_event=self.stop_event,
            is_task_active=True,
        )
        assert self.state.agent is not None
        self.state.agent._chat_id = chat_id
        self.server = server
        self.started = threading.Event()
        self.release = threading.Event()
        self.errors: list[BaseException] = []
        self.stopped = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> _HeldRun:
        agent_state.register(self.state)
        self.server.printer.subscribe_tab(self.task_key, self.state.tab_id)
        self.state.task_thread = self.thread
        self.thread.start()
        try:
            assert self.started.wait(5), "the run never emitted its first event"
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.release.set()
        self.thread.join(timeout=5)
        assert not self.thread.is_alive(), "the run did not end once released"

    def _run(self) -> None:
        printer = self.server.printer
        printer._thread_local.task_id = self.task_key
        try:
            printer.broadcast({"type": "text_delta", "text": "pre"})
            self.started.set()
            if not self.release.wait(timeout=10):
                raise TimeoutError("the run was never released")
            self.stopped = self.stop_event.is_set()
            printer.broadcast({"type": "text_delta", "text": "post"})
            with self.server._state_lock:
                self.state.is_task_active = False
                self.state.task_thread = None
        except BaseException as e:  # noqa: BLE001 — reported by the test
            self.errors.append(e)

    def assert_finished_unstopped(self) -> None:
        """Assert the run ended on its own after its release, never signalled to stop."""
        assert not self.thread.is_alive(), "the run did not end once released"
        assert self.errors == []
        assert not self.stopped, "the run was signalled to stop"
        assert not self.state.is_task_active


class _HistoryTest:
    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)

    def teardown_method(self) -> None:
        clear_agent_states()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class TestCloseTabDoesNotStopRunningTask(_HistoryTest):
    """``closeTab`` must NOT kill a running agent task."""

    def test_close_tab_keeps_thread_alive_and_finishes_task(self) -> None:
        server, events = _make_server()
        tab_id_a = "tab-A"
        with _HeldRun(server, tab_id_a, "chat-running-1") as run:
            server._handle_command({"type": "closeTab", "tabId": tab_id_a})

            assert agent_state.find_by_tab(tab_id_a) is run.state
            assert run.thread.is_alive(), "Agent thread must continue to run after closeTab"
            assert run.state.stop_event is run.stop_event
            assert not run.stop_event.is_set(), "closeTab must not signal stop"
        run.assert_finished_unstopped()
        assert [e["text"] for e in events if e.get("type") == "text_delta"] == ["pre"], (
            "the closed tab was unsubscribed: the post-release delta reaches no tab"
        )


class TestResumeRunningTaskReattachesLiveEvents(_HistoryTest):
    """Resuming a still-running task in a new tab rebinds the live
    agent so its subsequent events show up in the new tab."""

    def test_resume_running_task_subscribes_and_fans_out_events(
        self,
    ) -> None:
        task_id, chat_id = th._add_task("running task")
        th._append_chat_event(
            {"type": "text_delta", "text": "hi-from-history"},
            task_id=task_id,
        )

        server, events = _make_server()
        tab_id_a = "tab-A"
        tab_id_b = "tab-B"

        with _HeldRun(server, tab_id_a, chat_id, task_id=task_id) as run:
            server._handle_command({"type": "closeTab", "tabId": tab_id_a})
            assert agent_state.find_by_tab(tab_id_a) is run.state

            server._handle_command({
                "type": "resumeSession",
                "chatId": chat_id,
                "taskId": task_id,
                "tabId": tab_id_b,
            })

            assert agent_state.find_by_tab(tab_id_a) is run.state
            assert agent_state.find_by_tab(tab_id_b) is None
            assert run.state.task_thread is run.thread

            replays = [e for e in events if e.get("type") == "task_events"]
            assert len(replays) == 1
            assert replays[0]["tabId"] == tab_id_b
            assert replays[0]["chat_id"] == chat_id

            running_statuses = [
                e for e in events
                if e.get("type") == "status"
                and e.get("running") is True
                and e.get("tabId") == tab_id_b
            ]
            assert len(running_statuses) >= 1, (
                f"expected status running=True for {tab_id_b}, got {events}"
            )

            post_replay_idx = len(events)
        run.assert_finished_unstopped()

        post_deltas = [
            e for e in events[post_replay_idx:]
            if e.get("type") == "text_delta" and e.get("text") == "post"
        ]
        # The closed tab-A was unsubscribed at its close (no surface
        # shows it any more); the reopened tab-B is the task's only
        # viewer.
        assert [e["tabId"] for e in post_deltas] == [tab_id_b], (
            "Fan-out 'post' delta must reach exactly the new viewer tab "
            f"— got: {post_deltas}"
        )

    def test_resume_finished_task_does_not_rebind(self) -> None:
        """Replaying a completed task only loads history; no rebind."""
        task_id, chat_id = th._add_task("done task")
        th._append_chat_event(
            {"type": "text_delta", "text": "done"}, task_id=task_id,
        )
        server, events = _make_server()

        tab_id_b = "tab-B"
        server._handle_command({
            "type": "resumeSession",
            "chatId": chat_id,
            "taskId": task_id,
            "tabId": tab_id_b,
        })

        running = [
            e for e in events
            if e.get("type") == "status" and e.get("running") is True
        ]
        assert running == []

        replays = [e for e in events if e.get("type") == "task_events"]
        assert len(replays) == 1
        assert replays[0]["tabId"] == tab_id_b
