# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test: the task runner persists the per-task ``result`` row from the
YAML returned by ``ChatSorcarAgent.run`` even though the printer
recording has already been torn down by the time control returns to
``_TaskRunnerMixin._run_task_inner``.

Spec
----
1. The user runs task T1 in a fresh chat tab.  The agent's run (the
   real one, its model a local stand-in that calls ``finish``)
   returns the standard ``finish()`` YAML payload — ``success: true``
   plus a ``summary`` string.  Its ``type=result`` event IS broadcast
   (by :meth:`KISSAgent.perform_task` / :meth:`RelentlessAgent`) but
   reaches the printer BEFORE ``ChatSorcarAgent.run``'s ``finally``
   block calls ``stop_recording`` — by the time control returns to
   the task runner, the recording has already been popped and the
   thread-local ``task_id`` cleared, so ``peek_recording`` returns
   an empty list.
2. The task runner therefore cannot rely on
   ``_extract_result_summary`` for the persisted result.  It must
   parse the YAML return value of ``tab.agent.run`` and persist the
   ``summary`` field as ``task_history.result``.
3. When the user runs a second task T2 in the same chat,
   :meth:`ChatSorcarAgent.build_chat_prompt` loads T1's result from
   the DB and surfaces it under "### Result 1".  Without the fix,
   the row contains the sentinel string ``"No summary available"``;
   with the fix it contains the real summary.

The second task's prompt is read where it arrives: in the request the
stand-in model receives.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import unittest
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import (
    clear_agent_states,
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
    """Run *prompt* in *tab_id* on the stand-in endpoint *model_config*; join its worker."""
    earlier = set(threading.enumerate())
    server._handle_command({
        "type": "run", "prompt": prompt,
        "model": STANDIN_MODEL, "modelConfig": model_config,
        "classifyTasks": False, "workDir": work_dir,
        "tabId": tab_id, "autoCommit": True,
    })
    # The worker may already have left its registry slot: join it by name.
    join_run_workers(earlier, timeout=60)


class TestResultSummaryFromYaml(unittest.TestCase):
    """Without the fix, the second task's ``build_chat_prompt``
    preamble surfaces the sentinel string ``"No summary available"``
    as Result 1 — confirming that ``_extract_result_summary`` could
    not recover the summary after recording teardown.  The fix routes
    the persisted result through the YAML return value instead, so
    the real per-task summary appears.
    """

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.saved = redirect_persistence(self.tmpdir)
        self.addCleanup(restore_persistence, self.saved)
        init_repo(self.tmpdir)
        self.capture = PromptLog("remembered banana as the magic word", "second task done")
        self.standin = StandInModelServer(self.capture)
        self.addCleanup(self.standin.stop)
        self.server, self.events, self.lock = make_recording_server()
        self.addCleanup(clear_agent_states)

    def test_second_task_prompt_includes_real_first_summary(self) -> None:
        tab_id = "tab-chat"
        _run_and_wait(self.server, tab_id,
                      "remember the magic word: banana",
                      self.tmpdir, self.standin.model_config)

        rows = th._load_history(limit=10)
        assert rows, "expected first task to be persisted"
        first_result = rows[0]["result"]
        assert first_result != "No summary available", (
            "task runner persisted the sentinel instead of the YAML "
            "summary — _extract_result_summary cannot see the result "
            "event after stop_recording pops the buffer"
        )
        assert "banana" in str(first_result), (
            f"expected the real summary ('...banana...') in "
            f"task_history.result, got {first_result!r}"
        )

        _run_and_wait(self.server, tab_id, "what was the magic word?",
                      self.tmpdir, self.standin.model_config)
        assert len(self.capture.prompts) == 2

        second_prompt = self.capture.prompts[1]
        assert "Previous tasks and results" in second_prompt, (
            "second prompt should include the chat-history preamble"
        )
        assert "No summary available" not in second_prompt, (
            "second prompt must not surface the sentinel result row "
            "for the first task; build_chat_prompt is leaking the "
            "fallback string into the LLM context.  Prompt was:\n"
            + second_prompt
        )
        assert "banana" in second_prompt, (
            "second prompt should reference the real first-task "
            "summary (which contained 'banana') under '### Result 1'"
        )


if __name__ == "__main__":
    unittest.main()
