# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Sub-agent ``new_tab`` events must carry their own task id on a reused thread.

The very first thing a sub-agent's ``ChatSorcarAgent.run`` does is
``broadcast({"type": "new_tab", ...})`` — BEFORE it sets
``printer._thread_local.task_id`` to the new sub-agent's task key.  On
a thread that already ran a previous sub-agent, that thread-local
still carries the PREVIOUS sub-agent's task key, so
``JsonPrinter._inject_task_id`` would stamp the new_tab event with
the WRONG ``taskId`` (and ``WebPrinter.broadcast`` would then route
it through the previous tab's stream, recording / persisting it under
the previous task).  In the user-visible behaviour the freshly
spawned sub-agent's panels (including its ``result`` event) end up
wired through the wrong tab's stream.

The test forces thread reuse with a single-worker pool (one thread
runs all three sub-agents sequentially), captures every broadcast
post-``_inject_task_id``, and asserts that the injected ``taskId`` on
every ``new_tab`` payload matches that payload's own ``task_id`` field
(i.e. the new sub-agent's own task), never a previously-completed
sub-agent's task id.

The model is the local :class:`StandInModelServer`, answering every
call with ``finish`` (no mocks/patches).
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import _add_task
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.tests.server.conftest import redirect_persistence, restore_persistence
from kiss.tests.server.parallel_agent_harness import StandInModelServer, finish_response


def _always_finish(request: dict[str, Any]) -> dict[str, Any]:
    """Answer every model call with a ``finish`` tool call."""
    return finish_response()


class _RecordingPrinter(JsonPrinter):
    """Captures every broadcast event AFTER ``_inject_task_id`` runs.

    Records each event in the order it was emitted so tests can
    inspect both the injected ``taskId`` and the payload's own
    ``task_id`` (for ``new_tab`` events), then broadcasts it as
    :class:`JsonPrinter` does.
    """

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self._capture_lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        """Capture *event* with its ``taskId`` injected, then record and persist it."""
        event = self._inject_task_id(event)
        with self._capture_lock:
            self.events.append(dict(event))
        super().broadcast(event)


class TestNewTabStaleTaskId:
    """Sub-agent ``new_tab`` must never carry a stale prior sub-agent's taskId.

    A single ``ThreadPoolExecutor`` worker thread runs all three
    sub-agents sequentially (``max_workers=1``).  Without the fix,
    sub-agent N's ``new_tab`` broadcast inherits sub-agent N-1's
    ``printer._thread_local.task_id`` and is mis-stamped.
    """

    @pytest.fixture(autouse=True)
    def _environment(self, tmp_path: Path) -> Iterator[None]:
        # Each undo is registered as soon as its resource exists, so a
        # failure part-way through still undoes what was set up.
        with contextlib.ExitStack() as undo:
            self.tmpdir = str(tmp_path)
            undo.callback(restore_persistence, redirect_persistence(self.tmpdir))
            undo.callback(th._close_thread_db)
            undo.callback(agent_state.agent_states.clear)
            agent_state.agent_states.clear()
            self.standin = StandInModelServer(_always_finish)
            undo.callback(self.standin.stop)
            yield

    def test_new_tab_taskid_matches_subagent_not_previous(self) -> None:
        """Each ``new_tab`` event's injected ``taskId`` must be its own task id.

        The ``new_tab`` payload's snake_case ``task_id`` field carries
        the freshly-allocated task_history id for the new sub-agent;
        the injected camelCase ``taskId`` (used for fan-out / recording
        / persistence routing) must equal the same value (or be empty,
        meaning a global system event).  It must NEVER be a previous
        sub-agent's task id.
        """
        parent_task_id, parent_chat_id = _add_task(
            "parent task", chat_id="", extra={"model": "gpt-4o-mini"},
        )

        printer = _RecordingPrinter()
        model_config = self.standin.model_config

        def _run_subagent(idx: int) -> str:
            sub = ChatSorcarAgent(f"sub-{idx}")
            sub.resume_chat_by_id(parent_chat_id)
            sub._subagent_info = {"parent_task_id": parent_task_id}
            return sub.run(
                prompt_template=f"sub-task-{idx}",
                model_name="gpt-4o-mini",
                model_config=model_config,
                work_dir=self.tmpdir,
                printer=printer,
                is_parallel=True,
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            results = list(pool.map(_run_subagent, range(3)))

        assert len(results) == 3

        new_tab_events = [e for e in printer.events if e.get("type") == "new_tab"]
        assert len(new_tab_events) == 3, (
            f"Expected 3 new_tab events, got {len(new_tab_events)}: "
            f"{new_tab_events}"
        )

        offenders: list[dict[str, Any]] = []
        for ev in new_tab_events:
            payload_task_id = ev.get("task_id")
            injected = ev.get("taskId", "")
            if injected != "" and str(injected) != str(payload_task_id):
                offenders.append(ev)
        assert not offenders, (
            "Sub-agent new_tab broadcast(s) were stamped with a STALE "
            "task_id from a previous sub-agent on the reused worker "
            f"thread.  Offenders: {offenders}.  All new_tab events: "
            f"{new_tab_events}."
        )

        payload_ids = [str(ev["task_id"]) for ev in new_tab_events]
        assert len(set(payload_ids)) == 3, (
            f"Expected 3 distinct sub-agent task ids in new_tab payloads, "
            f"got {payload_ids}"
        )

        parent_recording = printer._recordings.get(str(parent_task_id), [])
        parent_new_tabs = [
            e for e in parent_recording if e.get("type") == "new_tab"
        ]
        assert not parent_new_tabs, (
            "A sub-agent's new_tab broadcast was recorded under the "
            f"parent task's recording: {parent_new_tabs}"
        )
