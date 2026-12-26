# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A SEA ``chat_id`` override re-echoes the run's prompt before its ``clear``.

Every ``run`` is announced to the clients as ``setTaskText`` (the
prompt echo) followed by ``clear``; the chat page opens the new
transcript with the text of the echo that precedes the ``clear``.  A
SEA whose settings pin ``chat_id`` makes ``_run_task`` broadcast a
SECOND ``clear`` for the same run (the overridden chat id), from the
worker thread, after a setup window in which the user may have
submitted a follow-up — which ``_cmd_run`` echoes as ``setTaskText``
too (it is queued as steering, no new run starts).  Without a fresh
echo of the run's own prompt right before the override ``clear``, the
page would open the re-cleared transcript with the follow-up's
text.

No mocks: a real ``AgentServer``, a real agent-script file, a real
worker thread and the agent's real run, whose model is a local
stand-in endpoint that answers ``finish`` at once.
"""

from __future__ import annotations

import contextlib
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from kiss.server import agent_state
from kiss.tests.persistence_helpers import retire_when_drained
from kiss.tests.server.conftest import (
    clear_agent_states,
    join_run_workers,
    make_capturing_server,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
)


def _finish_at_once(_request: dict[str, Any]) -> dict[str, Any]:
    """Answer every stand-in model request with a ``finish`` call."""
    return finish_response("ok")


class TestSeaChatOverrideReechoesPrompt(unittest.TestCase):
    """The override ``clear`` is preceded by the run's own prompt echo."""

    def setUp(self) -> None:
        # _drain_runs, registered last, runs first: it ends every run.
        # The test tree, the registry and the stand-in model are then
        # retired as one unit (last-in first-out), and only once no
        # worker the join gave up on is still running.
        self.earlier = set(threading.enumerate())
        retire = contextlib.ExitStack()
        self.addCleanup(retire_when_drained, retire.close)
        self.standin = StandInModelServer(_finish_at_once)
        retire.callback(self.standin.stop)
        self.server, self.events = make_capturing_server()
        retire.callback(clear_agent_states)
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-sea-chat-echo-")
        retire.callback(shutil.rmtree, self.tmpdir, True)
        self.addCleanup(self._drain_runs)

    def _drain_runs(self) -> None:
        """Stop every run still going and join its worker.

        A worker that outlives the join fails the test and is kept as a
        leftover, which defers the retirements until it has ended.
        """
        try:
            for state in agent_state.snapshot():
                # The worker clears ``stop_event`` when it leaves its slot.
                if (stop := state.stop_event) is not None:
                    stop.set()
        finally:
            join_run_workers(self.earlier)

    def test_override_clear_follows_a_fresh_prompt_echo(self) -> None:
        """Broadcast order: echo, clear, echo (same prompt), clear (SEA chat)."""
        work_dir = str(Path(self.tmpdir) / "plain")
        Path(work_dir).mkdir()
        script = Path(self.tmpdir) / "agent_script.py"
        script.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Sea(BaseSea):\n"
            "    def settings(self, settings):\n"
            "        return settings | {'chat_id': 'sea-pinned-chat'}\n",
            encoding="utf-8",
        )
        tab_id = "sea-echo-tab"
        admitted = agent_state.chat_admissions.get("sea-pinned-chat", 0)
        self.server._cmd_run({
            "type": "run",
            "prompt": "the run's own prompt",
            "tabId": tab_id,
            "workDir": work_dir,
            "useWorktree": False,
            "autoCommit": False,
            "model": STANDIN_MODEL,
            "modelConfig": self.standin.model_config,
            "classifyTasks": False,
            "seaPath": str(script),
        })
        # The worker may already have left its registry slot: join it by name.
        join_run_workers(self.earlier, timeout=60)
        # The move onto the SEA's chat counts as a run admitted to it: a
        # replay of that chat attached before the move is done again.
        assert agent_state.chat_admissions["sea-pinned-chat"] == admitted + 1

        announced = [
            (e["type"], e.get("text", e.get("chat_id")))
            for e in self.events
            if e.get("tabId") == tab_id
            and e.get("type") in ("setTaskText", "clear")
        ]
        clears = [a for a in announced if a[0] == "clear"]
        assert len(clears) == 2, announced
        assert clears[1] == ("clear", "sea-pinned-chat"), announced
        assert announced[0] == ("setTaskText", "the run's own prompt"), announced
        assert announced[-2:] == [
            ("setTaskText", "the run's own prompt"),
            ("clear", "sea-pinned-chat"),
        ], (
            "the override clear must follow a fresh echo of the run's own "
            f"prompt: {announced}"
        )
