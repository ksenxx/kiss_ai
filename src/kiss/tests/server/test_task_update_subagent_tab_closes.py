# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a finished task-update child never re-opens its tab.

The Task Info line polls ``getTaskUpdate`` while a tab shows a running
task; the daemon answers by asking the ``/eta`` agent about that task
(:func:`kiss.server.task_update.run_task_update_sea`) as an in-process
sub-agent of it.  Like every sub-agent, it has a nested tab only while
it runs: a reload of the chat page (a ``resumeSession`` of the parent)
that announced each finished update again would leave one dead tab per
periodic update.

Real daemon on a loopback WSS endpoint (:class:`DaemonLocalHarness`)
running the production agents against a local model endpoint
(:class:`StandInModelServer`): the parent's calls wait for the test's
release, the update child's call is answered at once.

The child's own tab (``task-{task}__update-{ms}``) is an id the daemon
made: no page made it, so it is nobody's in the tab registry, and what
names a tab that is nobody's goes to the owner's pages.
"""

from __future__ import annotations

import threading
from functools import partial
from typing import Any

from kiss.agents.sorcar import eta_observations
from kiss.agents.sorcar import persistence as _persistence
from kiss.server.server import _subagent_is_done
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
    request_text,
)
from kiss.tests.server.test_run_agent_subagent_tab import DaemonLocalHarness

PARENT_TAB_ID = "webtab-updated-1"
PARENT_MARKER = "long running parent task tu7"
# What the prompt of the panel's in-process ``/eta`` run names: the task and the instant.
CHILD_MARKER = eta_observations.TARGET


def _respond(parent_release: threading.Event, request: dict[str, Any]) -> dict[str, Any]:
    """Answer the update child at once; hold the parent's call until *parent_release*.

    The child's prompt quotes the parent's (chat context), so the
    child's marker is tested first.
    """
    if not CHILD_MARKER.search(request_text(request)):
        parent_release.wait(timeout=60)
        return finish_response("parent done")
    return finish_response("<h4>Done so far</h4><ul><li>read parser.py</li></ul>")


class TaskUpdateSubagentTabClosesTest(DaemonLocalHarness):
    """The task-update child's tab closes when done and stays closed on replay."""

    def _start_parent(
        self, received: list[dict[str, Any]], model_config: dict[str, Any],
    ) -> str:
        """Run the parent on the viewer's tab against *model_config*; return its task id."""
        self._send_from_viewer({
            "type": "run",
            "tabId": PARENT_TAB_ID,
            "prompt": PARENT_MARKER,
            "workDir": self.repo,
            "model": STANDIN_MODEL,
            "modelConfig": model_config,
            "classifyTasks": False,
            "useWebTools": False,
            "useWorktree": False,
            "autoCommit": False,
        })
        settings = self._wait_for(
            lambda: next(
                (
                    e for e in list(received)
                    if e.get("type") == "task_settings"
                    and e.get("tabId") == PARENT_TAB_ID
                    and (e.get("settings") or {}).get("task_id")
                ),
                None,
            ),
            what="the parent's persisted task id",
        )
        return str(settings["settings"]["task_id"])

    def _request_update(self, received: list[dict[str, Any]]) -> str:
        """Poll ``getTaskUpdate`` for the parent's tab; return the child's task id."""
        # ``refresh: true`` is the panel's refresh button: it forces a
        # run even when a fresh report exists.  The reply itself is a
        # direct ``taskUpdate``; the child's ``new_tab`` is broadcast.
        self._send_from_viewer({
            "type": "getTaskUpdate",
            "tabId": PARENT_TAB_ID,
            "knownSig": "",
            "token": "t1",
            "refresh": True,
        })
        new_tab = self._wait_for(
            lambda: next(
                (
                    e for e in list(received)
                    if e.get("type") == "new_tab"
                    and e.get("parent_tab_id") == PARENT_TAB_ID
                ),
                None,
            ),
            what="new_tab broadcast for the task-update child",
        )
        child_task_id = str(new_tab.get("task_id") or "")
        assert child_task_id, f"new_tab carries no task id: {new_tab!r}"
        # What the chat page does on ``new_tab``: open the nested tab and
        # attach it to the child's session.
        self._resume(received, child_task_id, f"{PARENT_TAB_ID}__sub_{child_task_id}", "child")
        return child_task_id

    def _resume(
        self, received: list[dict[str, Any]], task_id: str, tab_id: str, replay_id: str,
    ) -> list[dict[str, Any]]:
        """Replay *task_id* on *tab_id* as the replay *replay_id*; return that replay's frames.

        The daemon stamps every frame of the answer with *replay_id*
        and ends it with a ``replayDone`` of it, sent after the replay
        has walked the task's children: frames of another replay, or
        of none, are not this one's.
        """
        self._send_from_viewer({
            "type": "resumeSession", "taskId": task_id, "tabId": tab_id, "replayId": replay_id,
        })
        done = self._wait_for(
            lambda: [
                e for e in list(received)
                if e.get("type") == "replayDone" and e.get("replayId") == replay_id
            ],
            what=f"the end of replay {replay_id}",
        )
        assert "error" not in done[0], done[0]
        return [e for e in list(received) if e.get("replayId") == replay_id]

    @staticmethod
    def _events_for_tab(
        received: list[dict[str, Any]], kind: str, tab_id: str,
    ) -> list[dict[str, Any]]:
        return [
            e for e in list(received)
            if e.get("type") == kind and e.get("tab_id") == tab_id
        ]

    def _assert_replay_closes_child(
        self,
        received: list[dict[str, Any]],
        parent_task_id: str,
        child_task_id: str,
        replay_id: str,
    ) -> None:
        """Replay the parent (what a reload does) as *replay_id* and check the child's fate."""
        parent_sub_tab = f"{PARENT_TAB_ID}__sub_{child_task_id}"
        frames = self._resume(received, parent_task_id, PARENT_TAB_ID, replay_id)
        assert [
            e for e in frames if e.get("type") == "task_events" and e.get("tabId") == PARENT_TAB_ID
        ], "the replay sent no transcript of the parent"
        assert self._events_for_tab(frames, "subagentDone", parent_sub_tab), (
            "the replay did not end the finished task-update child's tab"
        )
        # Only the replay is judged: a viewer that attached while the child
        # still ran was rightly told to open its tab and
        # then to close it, which a child that ends a few milliseconds
        # later (the clean-up of a sub-agent's processes) makes common.
        assert self._events_for_tab(frames, "openSubagentTab", parent_sub_tab) == [], (
            "a finished task-update child must not be re-opened"
        )

    def test_finished_update_child_stays_closed_on_replay(self) -> None:
        """Live ``subagentDone`` closes the tab; every replay repeats it."""
        parent_release = threading.Event()
        model = StandInModelServer(partial(_respond, parent_release))
        # Cleanups run in reverse: the parent is released, its run is
        # joined, and the endpoint it calls stops last.
        self.addCleanup(model.stop)
        self.addCleanup(self._join_tasks)
        self.addCleanup(parent_release.set)
        received = self._open_viewer()
        parent_task_id = self._start_parent(received, model.model_config)
        try:
            child_task_id = self._request_update(received)
            child_tab_prefix = f"task-{parent_task_id}__update-"
            parent_sub_tab = f"{PARENT_TAB_ID}__sub_{child_task_id}"
            # 1. The live run announces its own tab closed when done —
            # both the daemon-side id and the chat page's nested tab.
            self._wait_for(
                lambda: [
                    e for e in list(received)
                    if e.get("type") == "subagentDone"
                    and str(e.get("tab_id", "")).startswith(child_tab_prefix)
                ],
                what="live subagentDone for the task-update child",
            )
            self._wait_for(
                lambda: self._events_for_tab(
                    received, "subagentDone", parent_sub_tab,
                ),
                what="subagentDone for the chat page's nested update tab",
            )
            # The row is persisted under the parent: a replay of the
            # parent ends the child's tab from it.
            self._wait_for(
                lambda: next(
                    (
                        row for row in
                        _persistence._load_subagent_rows_by_parent_task_id(
                            parent_task_id,
                        )
                        if str(row.get("task_id")) == child_task_id
                    ),
                    None,
                ),
                what="the persisted task-update child row",
            )
            # Wait until the child is no longer registered as running;
            # ``_subagent_is_done`` is what decides the replay branch.
            self._wait_for(
                lambda: _subagent_is_done(child_task_id),
                what="the child to leave the agent-state registry",
            )

            # 2. Reload while the parent still runs.
            self._assert_replay_closes_child(
                received, parent_task_id, child_task_id, "while-running",
            )
        finally:
            parent_release.set()
        self._wait_for(
            lambda: any(
                e.get("type") == "result"
                and e.get("tabId") == PARENT_TAB_ID
                and str(e.get("taskId")) == parent_task_id
                for e in list(received)
            ),
            what="the parent's result",
        )
        # 3. Reload / history click once the parent's run has ended.
        self._join_tasks()
        self._assert_replay_closes_child(
            received, parent_task_id, child_task_id, "after-the-end",
        )
