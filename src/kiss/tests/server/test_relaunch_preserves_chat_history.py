# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression: after a daemon restart and a page reload, submitting a new
task to a restored tab must continue the tab's prior chat session — the
agent must receive the "Previous tasks and results" preamble built from
the tasks that ran in that chat before the restart.

Reproduces the following bug:

1. User runs a task in a chat tab.  The tab's frontend state records
   ``backendChatId = X`` and the daemon persists the task under
   ``chat_id = X``.
2. The daemon is stopped.
3. The daemon is started again and the page is reloaded.  The page
   restores its tabs from persisted state and posts a ``ready`` message
   whose ``restoredTabs`` array names ``{tabId=T, chatId=X}``, which
   reaches the freshly started daemon as a ``resumeSession`` command.
4. The daemon's ``_replay_session`` handles ``resumeSession`` by
   recording ``_tab_chat_views[T] = X``.  After a cold daemon restart
   no agent state exists yet, so *only* ``_tab_chat_views`` gets the
   association.
5. User submits a new prompt on the SAME tab.  ``_cmd_run`` opens a
   fresh ``AgentState`` for ``T`` with an empty ``chat_id``,
   mints a brand new UUID chat id, and runs the task.  The
   ``ChatSorcarAgent.build_chat_prompt`` call therefore queries
   ``_load_chat_context`` for the FRESH uuid, finds nothing, and sends
   the LLM an empty preamble — the previous conversation is lost.

The end-to-end test drives the real :class:`AgentServer` through
``_handle_command`` exactly as the daemon's dispatcher would, from a cold
start.  The run's model is a local stand-in endpoint, which captures
the augmented prompt :meth:`ChatSorcarAgent.build_chat_prompt` produced
as the model received it; the test also inspects the final ``chat_id``
recorded on the tab's agent state.
"""

from __future__ import annotations

import threading
import unittest
from typing import Any

from kiss.agents.sorcar.persistence import (
    _add_task,
    _flush_chat_events,
    _load_chat_context,
    _save_task_result,
)
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.server.conftest import join_run_workers
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
    request_text,
)
from kiss.tests.server.test_autocommit_wire_toggle import _FakeCredentials


class TestRelaunchPreservesChatHistory(unittest.TestCase):
    """End-to-end: after a daemon cold-start, a restored tab's follow-up
    task must inherit the prior chat_id (and the LLM prompt must include
    the previous conversation)."""

    def setUp(self) -> None:
        self.home = IsolatedKissHome(prefix="kiss-relaunch-history-")
        self.addCleanup(self.home.cleanup)
        self.home.write_config(max_budget=5.0, use_web_browser=False)
        self.credentials = _FakeCredentials()
        self.addCleanup(self.credentials.restore)
        # The text of every request the run's model received.
        self.requests: list[str] = []
        self.standin = StandInModelServer(self._respond)
        self.addCleanup(self.standin.stop)
        self.earlier = set(threading.enumerate())
        # Runs first: the run ends before its model and home go.
        self.addCleanup(join_run_workers, self.earlier)
        self.tmpdir = str(self.home.repo)

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request_text(request))
        return finish_response("ok")

    def test_restored_tab_submit_preserves_prior_chat(self) -> None:
        prior_chat_id = "chat-relaunch-fixture-000000000001"
        task_id, chat_id = _add_task(
            "First user prompt from the prior session",
            chat_id=prior_chat_id,
            extra={
                "model": STANDIN_MODEL,
                "work_dir": self.tmpdir,
                "version": "test",
            },
        )
        assert chat_id == prior_chat_id
        _save_task_result(
            task_id=task_id,
            result="Prior assistant answer that the LLM must see next time.",
        )
        _flush_chat_events()

        ctx = _load_chat_context(prior_chat_id)
        assert len(ctx) == 1, ctx
        assert "prior session" in str(ctx[0]["task"] or "")
        assert "Prior assistant answer" in str(ctx[0]["result"] or "")

        server = AgentServer()
        tab_id = "tab-restored-after-relaunch"
        server._handle_command(
            {
                "type": "resumeSession",
                "chatId": prior_chat_id,
                "tabId": tab_id,
            },
        )
        server._handle_command(
            {
                "type": "run",
                "prompt": "Second user prompt after the relaunch",
                "model": STANDIN_MODEL,
                "modelConfig": self.standin.model_config,
                "workDir": self.tmpdir,
                "tabId": tab_id,
                "autoCommit": True,
                "isParallel": False,
                "useWebTools": False,
                "maxBudget": 5.0,
            },
        )
        self.assertTrue(
            wait_for(lambda: bool(self.requests), timeout=60),
            "the submitted task never reached its model",
        )
        join_run_workers(self.earlier, timeout=60)

        tab_state = agent_state.find_by_tab(tab_id)
        assert tab_state is not None, (
            "server-owned agent state for the tab disappeared after the run"
        )
        self.assertEqual(
            tab_state.chat_id, prior_chat_id,
            f"Restored tab lost its prior chat_id after relaunch: "
            f"chat_id={tab_state.chat_id!r} expected={prior_chat_id!r}",
        )

        # The first request carries the prompt the run was given.
        agent_prompt = self.requests[0]
        self.assertIn(
            "Previous tasks and results", agent_prompt,
            "The LLM prompt is missing the chat-history preamble — "
            "the prior conversation was not surfaced to the model.",
        )
        self.assertIn(
            "First user prompt from the prior session", agent_prompt,
            "The prior task text is missing from the LLM prompt.",
        )
        self.assertIn(
            "Prior assistant answer", agent_prompt,
            "The prior task result is missing from the LLM prompt.",
        )
        self.assertIn(
            "Second user prompt after the relaunch", agent_prompt,
            "The newly submitted prompt is missing from the LLM prompt.",
        )

        _flush_chat_events()
        ctx_after = _load_chat_context(prior_chat_id)
        titles = [str(e.get("task", "") or "") for e in ctx_after]
        self.assertTrue(
            any("Second user prompt after the relaunch" in t for t in titles),
            f"New task was not persisted under the prior chat_id; "
            f"history for {prior_chat_id!r} = {titles!r}",
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
