# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test: loading a finished task from history and then running a new
task in the same chat tab must carry the prior chat context into the
augmented prompt the underlying agent receives.

Spec
----
1. A previous task (T1) with result R1 is persisted in ``history.db``
   under chat id X.
2. The user clicks the history row for T1.  The frontend's
   ``createNewTab()`` allocates a fresh tab with a new uuid Y and sends:

       ``newChat`` (tabId=Y)  →  ``resumeSession`` (chatId=X, taskId=t1,
       tabId=Y)

   ``tab_id`` (Y) and ``chat_id`` (X) are orthogonal — the backend
   routes the chat lookup by chat_id while the tab id stays the
   frontend's own routing key.
3. The user types a new task (T2) and presses Run.  The backend's
   ``_run_task_inner`` builds a fresh agent that ultimately calls
   :meth:`SorcarAgent.run` with the augmented prompt produced by
   :meth:`ChatSorcarAgent.build_chat_prompt`.
4. The augmented prompt MUST contain both the prior task T1 and its
   result R1 — otherwise the new run starts with no memory of the
   conversation, defeating the purpose of "resume chat".

The bug being reproduced: when ``_replay_session`` finishes by
re-setting ``tab.chat_id = X``, but a later ``_cmd_run`` overwrites
``tab.chat_id`` with the tab id passed in the command and the chat
context lookup ends up pointing at a chat id that has no rows.

The runs are real, their model a local stand-in that calls ``finish``;
the test reads the prompt in the request that model receives and
asserts the prior task text appears verbatim.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import unittest
from typing import Any, cast

import kiss.agents.sorcar.persistence as th
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import (
    init_repo,
    join_run_workers,
    make_recording_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    PromptLog,
    StandInModelServer,
)


def _run_and_wait(server: AgentServer, tab_id: str, prompt: str,
                  work_dir: str, model_config: dict[str, Any]) -> None:
    """Run *prompt* in *tab_id* on the stand-in model and join its worker, however fast it ends.

    The worker is found among the threads alive after the command, not
    through the tab's state, which a fast run clears before a lookup.
    """
    earlier = set(threading.enumerate())
    server._handle_command({
        "type": "run", "prompt": prompt,
        "model": STANDIN_MODEL, "modelConfig": model_config,
        "classifyTasks": False, "workDir": work_dir,
        "tabId": tab_id,
    })
    join_run_workers(earlier, timeout=60)


class TestHistoryContinuationContext(unittest.TestCase):
    """After loading a finished task from history and starting a new
    task in a tab, the augmented prompt must include the prior task and
    its result, whether the tab id is derived from the chat id or is a
    fresh uuid (``createNewTab`` allocates one when the chat id is
    already taken by another open tab).  The second shape reproduces
    the bug where ``_cmd_run`` overwrote the chat id set by
    ``_replay_session`` with the incoming ``tabId``.
    """

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.saved = redirect_persistence(self.tmpdir)
        self.addCleanup(restore_persistence, self.saved)
        self.addCleanup(self._clear_states)
        init_repo(self.tmpdir)
        self.capture = PromptLog("first done", "second done")
        self.standin = StandInModelServer(self.capture)
        self.addCleanup(self.standin.stop)
        self.server, self.events, self.lock = make_recording_server()

    @staticmethod
    def _clear_states() -> None:
        with agent_state.STATE_LOCK:
            agent_state.agent_states.clear()

    def _resume_then_follow_up(self, word: str, tab_from_chat: bool) -> None:
        """Run a task naming *word*, open it in a new tab, and ask a follow-up there.

        The new tab's id is derived from the chat id when *tab_from_chat*,
        else a fresh one unrelated to it.
        """
        _run_and_wait(self.server, "tab-first", f"remember the magic word: {word}",
                      self.tmpdir, self.standin.model_config)
        first_prompt = self.capture.prompts[0]
        self.assertNotIn("Previous tasks and results", first_prompt)
        self.assertIn(word, first_prompt)

        rows = th._load_history(limit=10)
        self.assertTrue(rows, "expected first task to be persisted")
        chat_id = str(rows[0]["chat_id"])
        task_id = cast(str, rows[0]["id"])
        self.assertTrue(chat_id, "expected non-empty chat_id")
        self.assertIn("first done", str(rows[0].get("result", "")))

        history_tab = "tab_" + chat_id if tab_from_chat else "tab-viewer"
        self.server._handle_command({"type": "newChat", "tabId": history_tab})
        self.server._handle_command({
            "type": "resumeSession",
            "id": chat_id,
            "taskId": task_id,
            "tabId": history_tab,
        })
        self.assertEqual(self.server._tab_chat_views.get(history_tab, ""), chat_id)

        _run_and_wait(self.server, history_tab, "what was the magic word?", self.tmpdir,
                      self.standin.model_config)

        self.assertEqual(len(self.capture.prompts), 2)
        second_prompt = self.capture.prompts[1]
        self.assertIn("Previous tasks and results", second_prompt)
        self.assertIn(word, second_prompt)
        self.assertIn("### Result 1", second_prompt)
        self.assertIn("first done", second_prompt)
        self.assertIn("what was the magic word?", second_prompt)

    def test_new_task_after_history_load_includes_prior_context(self) -> None:
        self._resume_then_follow_up("banana", tab_from_chat=True)

    def test_followup_with_distinct_tab_id_keeps_context(self) -> None:
        self._resume_then_follow_up("pineapple", tab_from_chat=False)


if __name__ == "__main__":
    unittest.main()
