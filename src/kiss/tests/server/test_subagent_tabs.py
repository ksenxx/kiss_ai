# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the tabs of the sub-agents a chat's ``run_parallel`` starts.

``run_parallel`` is N ``run_agent`` calls: every sub-task is submitted
to the kiss-web daemon (:mod:`kiss.agents.sorcar.agent_dispatch`).  A
real daemon on a private loopback endpoint (:class:`DaemonLocalHarness`)
runs a parent and its three children for real against the loopback
stand-in model (:class:`DrainedStandInServer`), watched by a chat-page-like
viewer that opens each sub-agent's tab on ``new_tab`` (what media/main.js
does).  The children are held at their first model call until the viewer
holds all three tabs, so their whole run streams live to it.

The test checks that:

- a ``new_tab`` names each sub-task and the calling tab;
- each child's ``result`` reaches its own sub-agent tab (the positive
  control), and a ``subagentDone`` closes that tab;
- the parent tab renders exactly one ``result``, the parent's: no
  child's result, nor any other frame of a child, lands in it.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from kiss.agents.sorcar import cron_agent
from kiss.tests.agents.sorcar.test_finish_summary_html_e2e import DrainedStandInServer
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    finish_response,
    request_text,
    tool_call_response,
)
from kiss.tests.server.test_run_agent_subagent_tab import DaemonLocalHarness

PARENT_TAB_ID = "webtab-subagent-tabs-1"
KIDS = ("KID-1", "KID-2", "KID-3")


class TestSubagentTabEvents(DaemonLocalHarness):
    """A chat's ``run_parallel`` children stream to their own tabs only."""

    def setUp(self) -> None:
        super().setUp()
        # Inside the daemon, run_parallel submits its sub-tasks back
        # through the daemon's own local endpoint, which the scheduler
        # records at boot.
        stop = cron_agent.start_scheduler_thread(
            interval=3600, endpoint_file=str(self.endpoint_file),
        )
        self.addCleanup(cron_agent.stop_scheduler_thread, stop)
        self.gate_timeouts: list[str] = []
        self.parent_calls = 0
        self.watched = threading.Event()
        # ``stop`` cuts off every request and joins every handler, so it
        # runs after the held children are released (cleanups run last first).
        self.model = DrainedStandInServer(self._respond)
        self.addCleanup(self.model.stop)
        self.addCleanup(self.watched.set)

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        """Script the parent (fan out, then finish) and hold each child until watched."""
        text = request_text(request).rstrip()
        for kid in KIDS:
            if text.endswith(f"{kid} say done"):
                if not self.watched.wait(timeout=60):
                    self.gate_timeouts.append(kid)
                return finish_response(f"SUB-RESULT-{kid}")
        self.parent_calls += 1
        if self.parent_calls == 1:
            return tool_call_response(
                "run_parallel", {"tasks": json.dumps([f"{kid} say done" for kid in KIDS])},
            )
        return finish_response("PARENT-RESULT")

    def _watch_children(self, received: list[dict[str, Any]]) -> dict[str, str]:
        """Open a viewer tab for each announced child; return ``{task_id: tab_id}``.

        Releases the children once the daemon acknowledged all three
        subscriptions (an ``openSubagentTab`` per tab).
        """
        tabs: dict[str, str] = {}
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            events = list(received)
            for ev in events:
                task_id = str(ev.get("task_id") or "")
                if ev.get("type") == "new_tab" and task_id and task_id not in tabs:
                    self.assertEqual(ev.get("parent_tab_id"), PARENT_TAB_ID, ev)
                    tabs[task_id] = f"{PARENT_TAB_ID}__sub_{task_id}"
                    self._send_from_viewer(
                        {"type": "resumeSession", "taskId": task_id, "tabId": tabs[task_id]},
                    )
            opened = {str(e.get("tab_id")) for e in events if e.get("type") == "openSubagentTab"}
            if len(tabs) == len(KIDS) and set(tabs.values()) <= opened:
                self.watched.set()
                return tabs
            time.sleep(0.02)
        types = [e.get("type") for e in received]
        raise AssertionError(f"children not all watched: {tabs}, {types}")

    def test_children_stream_to_their_own_tabs_and_only_the_parent_result_to_the_parent(
        self,
    ) -> None:
        received = self._open_viewer()
        self._send_from_viewer({
            "type": "run",
            "tabId": PARENT_TAB_ID,
            "prompt": "PARENT-TASK fan out to sub-agents",
            "workDir": self.repo,
            "model": STANDIN_MODEL,
            "modelConfig": self.model.model_config,
            "useWorktree": False,
            "autoCommit": False,
            "isParallel": True,
            "useWebTools": False,
            "classifyTasks": False,
            "maxBudget": 8.0,
        })
        tabs = self._watch_children(received)
        self._wait_for(
            lambda: set(tabs.values()) <= {
                str(e.get("tab_id")) for e in list(received) if e.get("type") == "subagentDone"
            },
            timeout=60,
            what=f"subagentDone for every sub-agent tab {sorted(tabs.values())}",
        )
        self._wait_for(
            lambda: any(
                e.get("type") == "result" and e.get("tabId") == PARENT_TAB_ID
                for e in list(received)
            ),
            timeout=60,
            what="the parent's result",
        )
        self._fence_viewer(received)
        self.assertEqual(self.gate_timeouts, [])
        events = list(received)

        # Positive control: each child's own result reached its own tab.
        for kid_task, kid_tab in tabs.items():
            texts = [
                str(e.get("text", "")) for e in events
                if e.get("type") == "result" and e.get("taskId") == kid_task
            ]
            self.assertEqual(len(texts), 1, (kid_task, texts))
            self.assertIn(
                kid_task,
                {str(e.get("taskId")) for e in events
                 if e.get("type") == "result" and e.get("tabId") == kid_tab},
            )
        child_texts = sorted(
            str(e.get("text", "")) for e in events
            if e.get("type") == "result" and e.get("taskId") in tabs
        )
        self.assertEqual(
            [kid for kid in KIDS if any(f"SUB-RESULT-{kid}" in t for t in child_texts)],
            list(KIDS), child_texts,
        )

        # The parent tab renders the parent's result alone, and every frame
        # stamped with the parent tab carries the parent's task id or none.
        # The parent's id comes from its own run admission (task_settings).
        parent_ids = {
            str(e.get("taskId")) for e in events
            if e.get("type") == "task_settings" and e.get("tabId") == PARENT_TAB_ID
            and not e["settings"].get("is_subagent")
        }
        self.assertEqual(len(parent_ids), 1, parent_ids)
        parent_results = [
            e for e in events if e.get("type") == "result" and e.get("tabId") == PARENT_TAB_ID
        ]
        self.assertEqual(len(parent_results), 1, parent_results)
        self.assertIn("PARENT-RESULT", str(parent_results[0].get("text", "")))
        self.assertEqual({parent_results[0].get("taskId")}, parent_ids)
        foreign = [
            (e.get("type"), e.get("taskId")) for e in events
            if e.get("tabId") == PARENT_TAB_ID and e.get("taskId") and e["taskId"] not in parent_ids
        ]
        self.assertEqual(foreign, [])
