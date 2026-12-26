# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: prompt / system-prompt panels must appear at submit time.

Issue reproduced here
---------------------
When a task is submitted from the chat page, the authoritative
``prompt`` / ``system_prompt`` events are emitted deep inside
``KISSAgent.run`` — AFTER the git pre-snapshot, chat-context loading
and model/tool setup — so the chat page shows an empty tab for the first
seconds after submit.

The fix (``_TaskRunnerMixin._broadcast_early_prompts``) broadcasts
optimistic ``early``-flagged panels the moment the task thread starts,
scoped to the launching tab and excluded from recording/persistence so
replayed sessions still contain exactly one authoritative pair.

The agent stack is real down to the model (``_run_task`` →
``ChatSorcarAgent.run`` → ``SorcarAgent.run`` → the LLM-driven
``RelentlessAgent.run``), and the model is a local stand-in that calls
``finish`` at once: the authoritative events are the ones
``KISSAgent.run`` emits (``system_prompt`` first, then ``prompt``).
The test holds the task thread at the entry of the LLM-driven run
(:class:`Pause`) to look at the panels while the slow setup would
still be running.  Broadcasts go through :class:`MemoryPrinter`, which
records and persists like the production ``WebPrinter``.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
from functools import partial
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files
from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import (
    init_repo,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
)
from kiss.tests.server.pause import Pause


def _entered_by(threads: list[threading.Thread], _frame_locals: dict[str, Any]) -> bool:
    """Note the entering thread and hold it: a *matching* of :class:`Pause`, with ``partial``."""
    threads.append(threading.current_thread())
    return True


def _finish_at_once(_request: dict[str, Any]) -> dict[str, Any]:
    """Answer every stand-in model request with a ``finish`` call."""
    return finish_response("done")


def _prompt_panels(events: list[dict[str, Any]], tab_id: str, early: bool) -> dict[str, Any]:
    """The ``prompt``/``system_prompt`` events of *tab_id*, by type, early or authoritative."""
    return {
        e["type"]: e for e in events
        if e.get("type") in ("prompt", "system_prompt")
        and bool(e.get("early")) is early and e.get("tabId") == tab_id
    }


class TestPromptPanelsEarly(unittest.TestCase):
    """Prompt / system-prompt panels must be broadcast at submit time."""

    def setUp(self) -> None:
        self.standin = StandInModelServer(_finish_at_once)
        self.addCleanup(self.standin.stop)
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)
        init_repo(self.tmpdir)
        self.printer = MemoryPrinter()
        self.server = AgentServer(printer=self.printer)

    def tearDown(self) -> None:
        agent_state.agent_states.clear()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _submit(self, tab_id: str, prompt: str) -> None:
        self.server._handle_command({
            "type": "run", "prompt": prompt,
            "model": STANDIN_MODEL, "modelConfig": self.standin.model_config,
            "classifyTasks": False,
            "workDir": self.tmpdir, "tabId": tab_id,
        })

    def _run_held(self, tab_id: str, prompt: str) -> list[dict[str, Any]]:
        """Submit *prompt* and return the events broadcast while the task thread
        is held at the entry of the inner run; the thread is joined after release."""
        entered: list[threading.Thread] = []
        with Pause(RelentlessAgent.run.__code__, partial(_entered_by, entered)) as setup:
            self._submit(tab_id, prompt)
            try:
                assert setup.paused.wait(30), "the inner agent run never started"
                held = list(self.printer.emitted)
            finally:
                setup.release()
                for worker in entered:
                    worker.join(60)
                    assert not worker.is_alive()
        assert not setup.expired
        return held

    def test_prompt_panels_appear_before_slow_setup_finishes(self) -> None:
        """Reproduction: while the inner agent's setup still runs, both
        panels are already on the launching tab (pre-fix: NO prompt event
        exists until the inner agent finishes its setup, seconds after
        submit)."""
        tab = "tab-early"
        user_prompt = "early-panel user prompt"
        held = self._run_held(tab, user_prompt)
        early = _prompt_panels(held, tab, early=True)
        assert set(early) == {"prompt", "system_prompt"}, f"got: {held}"
        assert early["prompt"].get("text") == user_prompt
        assert str(early["system_prompt"].get("text") or "").strip()
        assert all(not e.get("taskId") for e in early.values())
        assert not _prompt_panels(held, tab, early=False), (
            f"authoritative events arrived too soon: {held}"
        )
        post = list(self.printer.emitted)
        assert set(_prompt_panels(post, tab, early=False)) == {"prompt", "system_prompt"}, (
            f"got: {post}"
        )

    def test_early_prompt_events_are_not_persisted(self) -> None:
        """Replay correctness: the persisted event stream must contain
        ONLY the authoritative prompt pair — never the early copies
        (which have no task row and would duplicate panels on replay)."""
        tab = "tab-persist"
        self._run_held(tab, "persistence prompt")
        early = _prompt_panels(list(self.printer.emitted), tab, early=True)
        assert set(early) == {"prompt", "system_prompt"}
        assert all(not e.get("taskId") for e in early.values())
        th._flush_chat_events()
        conn = db_files.connect(str(th._DB_PATH))
        try:
            rows = conn.execute("SELECT event_json FROM events").fetchall()
        finally:
            conn.close()
        persisted = [json.loads(r[0]) for r in rows]
        early_rows = [e for e in persisted if e.get("early")]
        assert not early_rows, f"early events must never be persisted: {early_rows}"
        prompt_types = [
            e.get("type") for e in persisted
            if e.get("type") in ("prompt", "system_prompt")
        ]
        assert sorted(prompt_types) == ["prompt", "system_prompt"], (
            "persisted stream must contain exactly one authoritative "
            f"pair, got: {prompt_types}"
        )


if __name__ == "__main__":
    unittest.main()
