# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression: loading a still-running task into a freshly-opened tab
from the history panel must accept follow-up user input WHILE the task
is running (the typed text must reach the live agent, not be silently
dropped), and the viewer tab must transition out of the running state
when the task finishes (so the spinner in the tab title
disappears and the next user message starts a NEW task instead of
being lost forever).

Reproduces and pins two bugs in the multi-viewer routing layer:

1. **Follow-up input dropped on viewer tab.**
   ``_cmd_append_user_message`` queues the prompt onto the running
   task's ``agent_state.AgentState.pending_user_messages``.  A viewer
   tab created by a history-resume click is not the tab a live task
   was launched from, so a naive tab-keyed lookup finds no live task
   for it.  Without the routing fix, ``_cmd_append_user_message``
   decides the viewer's tab has no live task and silently drops the
   prompt — the user types a follow-up while the task runs, sees
   their text disappear from the input box, but the agent never sees
   the message.

2. **No ``status running=false`` reaches the viewer tab when the task
   ends.**  ``_run_task``'s ``finally`` broadcasts ``status
   running=false`` stamped with the launcher's ``tabId``.  Because the
   event already carries a ``tabId`` the transport routes it verbatim
   without consulting the per-task subscriber map, so the viewer tab
   never observes the running→idle transition.  Symptoms: the pulsing
   spinner in the viewer tab's title spins forever, the input
   box stays in "queue follow-up" mode, and the next user message is
   routed as an ``appendUserMessage`` against an already-finished
   task — getting dropped again.

The test drives the real ``AgentServer`` end-to-end through
``_handle_command``, the real ``_replay_session`` /
``_attach_viewer_to_running_chat`` paths, and the real ``_TaskRunnerMixin``
worker thread with the agent's real run loop.  Only the model is a
local stand-in endpoint: it holds the run's request until a release
event so we can perform follow-up actions WHILE the task is provably
still running, then ends the run with ``finish``.

The shared :class:`MemoryPrinter` mirrors :class:`WebPrinter` fan-out:
events with an explicit ``tabId`` pass verbatim and events that go
through the per-task subscriber map are duplicated once per subscribed
tab with the viewer's tab id stamped.

A run counts as ended only when its worker thread (found by its name,
``join_run_workers``) has exited: the worker clears ``task_thread``
before it broadcasts the viewers' ``running:false``, so the cleared
slot is not a completion signal.
"""

from __future__ import annotations

import contextlib
import functools
import shutil
import tempfile
import threading
import unittest
from typing import Any

from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.persistence_helpers import retire_when_drained
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import (
    clear_agent_states,
    init_repo,
    join_run_workers,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
    tool_names,
)


def _hold_run(
    release: threading.Event, started: threading.Event, request: dict[str, Any],
) -> dict[str, Any]:
    """The stand-in model's answer: hold a run in its model call, then end it.

    A run's request (one that offers ``finish``) signals *started* so
    the test can proceed knowing the worker thread is provably inside
    the run loop, then waits for *release* so follow-up actions occur
    WHILE the task is still running.  The answer is ``finish``: the
    run reads what was typed meanwhile, ends, and the post-run
    bookkeeping completes cleanly.
    """
    if "finish" in tool_names(request):
        started.set()
        release.wait(timeout=30)
    return finish_response()


class TestResumeRunningFollowupInput(unittest.TestCase):
    """End-to-end: history-resumed viewer tab accepts input during AND
    after a still-running task, and the running indicator clears when
    the task finishes."""

    def setUp(self) -> None:
        # Every worker ends before the model, the registry, the database
        # and the directory are taken away, even when a later setUp step
        # fails.  Those are retired as one unit (last-in first-out), and
        # only once no worker the join gave up on is still running.
        # Workers are found against this snapshot, so one that never
        # reached the model is joined too.
        self.earlier = set(threading.enumerate())
        retire = contextlib.ExitStack()
        self.addCleanup(retire_when_drained, retire.close)
        self.tmpdir = tempfile.mkdtemp()
        retire.callback(shutil.rmtree, self.tmpdir, True)
        retire.callback(restore_persistence, redirect_persistence(self.tmpdir))
        init_repo(self.tmpdir)
        self.printer = MemoryPrinter()
        self.server = AgentServer(printer=self.printer)
        self.release = threading.Event()
        self.started = threading.Event()
        standin = StandInModelServer(functools.partial(_hold_run, self.release, self.started))
        retire.callback(standin.stop)
        self.model_config = standin.model_config
        retire.callback(clear_agent_states)
        self.addCleanup(self._end_run)

    def _end_run(self) -> None:
        """Release the held run and wait until every worker the test started has exited."""
        self.release.set()
        join_run_workers(self.earlier)

    def _run(self, tab_id: str, prompt: str) -> None:
        """Send a ``run`` of *prompt* in *tab_id*, on the stand-in model."""
        self.server._handle_command({
            "type": "run", "prompt": prompt,
            "model": STANDIN_MODEL, "modelConfig": self.model_config,
            "classifyTasks": False,
            "workDir": self.tmpdir, "tabId": tab_id, "autoCommit": True,
        })

    def _start_blocking_task(self, tab_id: str, prompt: str) -> None:
        """Launch a task in *tab_id* and wait until it is provably
        inside its run loop, held at the model call."""
        self._run(tab_id, prompt)
        assert self.started.wait(timeout=30), (
            "task worker thread never reached the model call of its run loop"
        )

    def _events(self) -> list[dict[str, Any]]:
        return list(self.printer.emitted)

    def test_append_user_message_from_viewer_tab_reaches_live_agent(
        self,
    ) -> None:
        """The user types a follow-up into the viewer tab's input box
        WHILE the task is running — the prompt must reach the launcher
        tab's live agent, not be silently dropped."""
        tab_launcher, tab_viewer = "tab-launcher", "tab-viewer"
        self._start_blocking_task(tab_launcher, "long running task")
        launcher_state = agent_state.find_by_tab(tab_launcher)
        assert launcher_state is not None
        chat_id = launcher_state.chat_id
        assert chat_id

        self.server._handle_command(
            {"type": "newChat", "tabId": tab_viewer},
        )
        self.server._handle_command({
            "type": "resumeSession", "chatId": chat_id, "tabId": tab_viewer,
        })

        run_true_viewer = [
            e for e in self._events()
            if e.get("type") == "status"
            and e.get("running") is True
            and e.get("tabId") == tab_viewer
        ]
        assert run_true_viewer, (
            "viewer tab should have received status running=True "
            "stamped with its own tabId after resumeSession"
        )

        self.server._handle_command({
            "type": "appendUserMessage",
            "prompt": "viewer follow-up",
            "tabId": tab_viewer,
        })

        assert "viewer follow-up" in launcher_state.pending_user_messages, (
            "appendUserMessage from a history-resumed viewer tab was "
            "silently dropped instead of being routed to the live "
            f"agent on the launcher tab: launcher pending="
            f"{launcher_state.pending_user_messages!r}"
        )

        prompt_echoes_viewer = [
            e for e in self._events()
            if e.get("type") == "prompt"
            and e.get("text") == "viewer follow-up"
            and e.get("tabId") == tab_viewer
        ]
        assert prompt_echoes_viewer, (
            "viewer tab missing prompt echo for follow-up message"
        )

    def test_viewer_tab_receives_running_false_when_task_ends(
        self,
    ) -> None:
        """When the live task finishes, the viewer tab must receive a
        ``status running=false`` stamped with the viewer's own tabId so
        the spinner in its tab title turns off."""
        tab_launcher, tab_viewer = "tab-launcher", "tab-viewer"
        self._start_blocking_task(tab_launcher, "long running task")
        launcher_state = agent_state.find_by_tab(tab_launcher)
        assert launcher_state is not None
        chat_id = launcher_state.chat_id

        self.server._handle_command(
            {"type": "newChat", "tabId": tab_viewer},
        )
        self.server._handle_command({
            "type": "resumeSession", "chatId": chat_id, "tabId": tab_viewer,
        })

        mark = len(self._events())
        self._end_run()

        after_end = self._events()[mark:]
        running_false_viewer = [
            e for e in after_end
            if e.get("type") == "status"
            and e.get("running") is False
            and e.get("tabId") == tab_viewer
        ]
        assert running_false_viewer, (
            "viewer tab missing status running=False at task end — "
            "the spinner in the tab title would spin "
            "forever and the input box would stay in 'queue follow-up' "
            f"mode.  Got events for viewer tab: "
            f"{[e for e in after_end if e.get('tabId') == tab_viewer]!r}"
        )

    def test_new_run_from_viewer_tab_after_task_ends(self) -> None:
        """After the task ends, a fresh ``run`` command from the viewer
        tab must start a new task (not be silently dropped).  This
        mirrors the user typing a new task into the viewer's input
        textbox after the running task finished."""
        tab_launcher, tab_viewer = "tab-launcher", "tab-viewer"
        self._start_blocking_task(tab_launcher, "first task")
        launcher_state = agent_state.find_by_tab(tab_launcher)
        assert launcher_state is not None
        chat_id = launcher_state.chat_id

        self.server._handle_command(
            {"type": "newChat", "tabId": tab_viewer},
        )
        self.server._handle_command({
            "type": "resumeSession", "chatId": chat_id, "tabId": tab_viewer,
        })

        self._end_run()
        self.started.clear()
        self.release.clear()

        self._run(tab_viewer, "second task from viewer")
        assert self.started.wait(timeout=30), (
            "second task from the viewer tab never reached the agent "
            "run loop — the user's typed text was lost"
        )

        assert agent_state.find_by_tab(tab_viewer) is not None
        self._end_run()


if __name__ == "__main__":
    unittest.main()
