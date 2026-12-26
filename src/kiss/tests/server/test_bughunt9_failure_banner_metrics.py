# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 9: failure ``result`` banner reports cumulative agent counters.

``_run_task_inner`` persists per-task metrics as DELTAS against the
baselines captured just before each ``tab.agent.run`` call
(``sub_tokens_base`` / ``sub_cost_base`` / ``sub_steps_base`` — the
W2-F2 fix), because ``tab.agent`` can be REUSED across tasks on the
same tab: a task that ends with a pending worktree (merge/discard not
yet chosen) preserves the agent — and its cumulative
``total_tokens_used`` / ``budget_used`` / ``total_steps`` counters —
for the next task.

The per-subtask FAILURE broadcast inside the loop (and the outer
``except BaseException`` result broadcast) however reported the RAW
cumulative counters.  For a reused agent this leaked the PREVIOUS
task's tokens / cost / steps into the failure banner of the next task,
disagreeing with the (correct, delta-based) metrics persisted into the
same task's ``task_history.extra`` row and rendered in the history
sidebar.

This test drives the real ``AgentServer._run_task`` end-to-end with a
real ``ChatSorcarAgent`` whose counters start non-zero (simulating
the preserved-agent reuse) and whose ``run`` consumes a small known
delta before failing.  The broadcast ``result`` event must carry the
delta, not the cumulative total.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
)


class TestFailureBannerMetricsAreDeltas(unittest.TestCase):
    """Failure ``result`` events must report per-task metric deltas."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-bughunt9-metrics-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(agent_state.agent_states.clear)
        # A loopback endpoint admits the run on any host, provider or not;
        # the failing agent never calls it.
        standin = StandInModelServer(lambda _request: finish_response())
        self.addCleanup(standin.stop)
        self.model_config = standin.model_config
        self.server, self.events = make_capturing_server()

    def _result_events(self) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("type") == "result"]

    def test_reused_agent_failure_banner_uses_deltas(self) -> None:
        work_dir = str(Path(self.tmpdir) / "plain")
        Path(work_dir).mkdir()

        # Simulate the preserved-agent reuse: the tab's previous task
        # ended with a pending worktree, so its agent (and cumulative
        # counters) carry over into the next run's state.
        agent = ChatSorcarAgent("Sorcar")
        state = agent_state.AgentState(
            "task-metrics-tab",
            agent=agent,
            tab_id="metrics-tab",
            server_owned=True,
        )
        agent_state.register(state)
        agent.total_tokens_used = 1000
        agent.budget_used = 1.0
        agent.total_steps = 50

        def failing_run(**kwargs: object) -> str:
            assert agent is not None
            agent.total_tokens_used += 100
            agent.budget_used += 0.01
            agent.total_steps += 3
            raise RuntimeError("boom-metrics")

        agent.run = failing_run  # type: ignore[method-assign, assignment]

        self.server._run_task({
            "type": "run",
            "prompt": "bughunt9 metrics task",
            "tabId": "metrics-tab",
            "workDir": work_dir,
            "useWorktree": False,
            "autoCommit": False,
            "model": STANDIN_MODEL,
            "modelConfig": self.model_config,
        })

        results = self._result_events()
        assert results, "missing failure result broadcast"
        banner = results[-1]
        assert banner.get("success") is False
        assert "boom-metrics" in str(banner.get("text", ""))
        assert banner.get("total_tokens") == 100, (
            f"expected per-task delta 100 tokens, got "
            f"{banner.get('total_tokens')!r} (cumulative leak)"
        )
        assert banner.get("cost") == "$0.0100", (
            f"expected per-task delta cost $0.0100, got "
            f"{banner.get('cost')!r} (cumulative leak)"
        )
        assert banner.get("step_count") == 3, (
            f"expected per-task delta 3 steps, got "
            f"{banner.get('step_count')!r} (cumulative leak)"
        )


if __name__ == "__main__":
    unittest.main()
