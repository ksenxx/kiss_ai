# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A failed task's persisted step count equals the one its failure banner shows.

``_subtask_metrics`` feeds both the failure ``result`` banner and the
task's persisted ``task_history`` row, so the two can never disagree.
The test drives a real :class:`AgentServer` run against the loopback
stand-in model: the run's SEA has a broken ``tool_call_hook`` guard, so
each of the model's tool calls fails its step and the third consecutive
error ends the task.  The banner must report the three steps and the
run's own row (found by its id) must record the same count.

The ``step_count`` fallback of ``_subtask_metrics`` (for agents that
count steps in ``step_count`` rather than ``total_steps``) is not
reachable from a daemon run: the daemon's agent is always a
``ChatSorcarAgent``, which counts in ``total_steps``.
"""

from __future__ import annotations

import textwrap
from typing import Any

from kiss.agents.sorcar.persistence import _load_history
from kiss.tests.server.parallel_agent_harness import tool_call_response
from kiss.tests.server.test_chat_viewer_fanout_sweep1030 import (
    _captured,
    _rows_of,
    _RunHarness,
)

_TAB = "steps-fallback-tab"
_CHAT = "chat-steps-fallback"
_BROKEN_GUARD_SEA = textwrap.dedent(
    """
    from kiss.agents.seas.base.base_sea import BaseSea


    class Sea(BaseSea):
        def tool_call_hook(self, name, args):
            raise ValueError("steps-fallback broken guard")
    """
)


class TestPersistedStepsMatchFailureBanner(_RunHarness):
    """History row ``steps`` must match the failure banner's count."""

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        return tool_call_response("Bash", {"command": "true", "description": "step"})

    def test_history_row_steps_match_failure_banner(self) -> None:
        script = self.home.tmpdir / "broken_guard_sea.py"
        script.write_text(_BROKEN_GUARD_SEA, encoding="utf-8")
        self._finish(self._start(_TAB, _CHAT, "steps-fallback task", seaPath=str(script)))

        (row_id,) = _rows_of(_CHAT)
        banners = [e for e in _captured(self.printer) if e.get("type") == "result"]
        self.assertEqual(len(banners), 1, banners)
        banner = banners[0]
        self.assertIs(banner.get("success"), False, banner)
        self.assertIn("3 consecutive", str(banner.get("text")), banner)
        self.assertEqual(banner.get("step_count"), 3, banner)

        rows = [r for r in _load_history() if r.get("id") == row_id]
        self.assertEqual(len(rows), 1, row_id)
        self.assertEqual(rows[0].get("steps"), banner.get("step_count"), rows[0])
