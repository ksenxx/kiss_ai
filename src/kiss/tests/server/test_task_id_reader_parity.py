# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The server reads the agent's task id through one door.

``ChatSorcarAgent`` publishes the ``task_history`` row id of its
current run into ``_last_task_id`` under ``_task_id_lock`` and exposes
it as the ``last_task_id`` property, which reads under the *same*
lock.  Two server-side readers still reached past that property into
the private attribute:

* ``commands._admit_steer`` — stamps a follow-up prompt queued while
  a task runs, so the echo lands in the running task's transcript.
* ``json_printer._persist_event`` — decides which task an event
  belongs to before persisting it.

The consolidation makes both go through the property.  These
tests pin the behaviour that must survive that change — including the
one way it could silently go wrong: the property answers ``""`` where
the private attribute answered ``None``, so a reader that kept an
``is not None`` guard would start filing events under an EMPTY task
id, corrupting the event log of every task at once.

Everything is real: a real :class:`~kiss.server.server.AgentServer`,
real agents, a real temporary git repository, a real SQLite history
database and a real local OpenAI-compatible SSE endpoint.  No mock,
patch, fake or test double, and no paid model call.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
from typing import Any

import kiss.agents.sorcar.persistence as persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import (
    join_run_workers,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    CapturePrinter,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
    join_task_threads,
    request_text,
    wait_for,
)
from kiss.tests.server.test_autocommit_wire_toggle import _FakeCredentials

#: Marker routing the stand-in to the "block until released" script.
_BLOCK_MARKER = "K2-BLOCK-UNTIL-RELEASED"
#: The prompt queued while the first run is held.
_FOLLOWUP = "a follow-up typed mid-run"


class _ReaderHarness(unittest.TestCase):
    """Real server + agents + repo + local model endpoint."""

    def setUp(self) -> None:
        # Each cleanup is registered as its resource is acquired; they
        # run in reverse, the task threads joined first.
        self.home = IsolatedKissHome(prefix="kiss-k2-readers-")
        self.addCleanup(self.home.cleanup)
        self.repo = self.home.repo
        self.home.write_config(max_budget=5.0, use_web_browser=False)
        self.credentials = _FakeCredentials()
        self.addCleanup(self.credentials.restore)
        self.release = threading.Event()
        self.blocked = threading.Event()
        self.followup_seen = threading.Event()
        self.standin = StandInModelServer(self._respond)
        self.addCleanup(self.standin.stop)
        self.earlier = set(threading.enumerate())
        self.addCleanup(self._release_and_join)
        self.printer = CapturePrinter()
        self.server = AgentServer(printer=self.printer)
        self.server.work_dir = str(self.repo)

    def _release_and_join(self) -> None:
        """Release the held model call and join every task thread, failing on a straggler.

        The registered threads are joined first (one still to start is
        waited for), then every ``_run_task`` worker this test started,
        so a run whose slot is already cleared and the rerun its cleanup
        dispatches are joined too.  A straggler is kept as a leftover,
        so the isolated home is retired only once it has ended.
        """
        self.release.set()
        stragglers = join_task_threads(30)
        join_run_workers(self.earlier)
        self.assertEqual(stragglers, [], "a task thread outlived its 30 s join")

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        """Script the agent from the marker carried in the prompt."""
        text = request_text(request)
        if _FOLLOWUP in text:
            self.followup_seen.set()
        if _BLOCK_MARKER in text:
            self.blocked.set()
            self.release.wait(timeout=60)
            return finish_response("released")
        return finish_response("k2 readers done")

    def _run_cmd(
        self, prompt: str, *, tab_id: str = "k2-readers-tab",
    ) -> dict[str, Any]:
        """Build a ``run`` command for the real server."""
        return {
            "type": "run",
            "tabId": tab_id,
            "prompt": prompt,
            "model": STANDIN_MODEL,
            "workDir": str(self.repo),
            "isParallel": False,
            "useWebTools": False,
            "maxBudget": 5.0,
            "modelConfig": self.standin.model_config,
        }

    def _tab_agent(self, tab_id: str = "k2-readers-tab") -> Any:
        """Return the live agent the runner created for *tab_id*."""
        with agent_state.STATE_LOCK:
            state = agent_state.find_by_tab(tab_id)
        assert state is not None, "the runner never registered a state"
        return state.agent


class TestQueuedPromptIsStampedWithTheLiveTaskId(_ReaderHarness):
    """``commands._admit_steer`` resolves the running agent's id."""

    def test_followup_echo_carries_the_running_tasks_id(self) -> None:
        """A prompt typed mid-run is echoed into that run's transcript."""
        self.server._cmd_run(self._run_cmd(f"{_BLOCK_MARKER}: hold still"))
        self.assertTrue(
            self.blocked.wait(timeout=60), "the first run never reached the model",
        )
        agent = self._tab_agent()
        self.assertTrue(
            wait_for(lambda: bool(agent.last_task_id), timeout=30),
            "the run never published its task id",
        )
        running_task_id = agent.last_task_id

        self.server._cmd_run(self._run_cmd(_FOLLOWUP))

        echoes = [
            event
            for event in self.printer.events_of_type("prompt")
            if event.get("text") == _FOLLOWUP
        ]
        self.assertTrue(echoes, "the queued follow-up was never echoed")
        self.assertEqual(
            [event.get("taskId") for event in echoes],
            [running_task_id] * len(echoes),
            "the queued follow-up was not attributed to the running task",
        )
        self.release.set()
        # The follow-up is answered, by the run that read it or by the
        # rerun it got, before the cleanup joins the task threads: the
        # rerun's thread is then registered and joined too.
        self.assertTrue(
            self.followup_seen.wait(timeout=60), "the queued follow-up never ran",
        )


class TestEventsAreNeverFiledUnderAnEmptyTaskId(unittest.TestCase):
    """``json_printer._persist_event`` must reject an unpublished id."""

    def setUp(self) -> None:
        tmpdir = tempfile.mkdtemp(prefix="kiss-k2-unpublished-")
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(tmpdir))
        self.printer = CapturePrinter()

    def _broadcast(self, task_id: str, text: str) -> None:
        """Broadcast a display event of the state *task_id*."""
        self.printer.broadcast({"type": "text_end", "text": text, "taskId": task_id})

    def test_agent_that_never_ran_persists_nothing(self) -> None:
        """A state whose agent has not run yet files no events.

        ``last_task_id`` answers ``""`` (not ``None``) before the first
        run, so a reader that kept the old ``is not None`` guard would
        write every event of this state under an empty task id.
        """
        state = agent_state.AgentState(
            "k2-unpublished",
            chat_id="k2-unpublished-chat",
            tab_id="k2-unpublished-tab",
            server_owned=True,
            stop_event=threading.Event(),
        )
        agent = ChatSorcarAgent("K2 never ran")
        state.agent = agent
        agent_state.register(state)
        self.addCleanup(agent_state.unregister, state.task_id, state)
        self.assertEqual(agent.last_task_id, "")

        self._broadcast(state.task_id, "an event nobody owns")
        # Positive control: once the agent has published a row id, the
        # same state's event is filed under it.
        published, _ = persistence._add_task("k2 published", "")
        with agent._task_id_lock:
            agent._last_task_id = published
        self._broadcast(state.task_id, "an event its task owns")

        persistence._flush_chat_events()
        rows = persistence._get_db().execute("SELECT task_id, event_json FROM events")
        filed = [(task_id, json.loads(event)["text"]) for task_id, event in rows]
        self.assertEqual(
            filed,
            [(published, "an event its task owns")],
            "an event of the unpublished run was persisted",
        )


if __name__ == "__main__":  # pragma: no cover — manual runs
    unittest.main()
