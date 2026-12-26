# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Transport-level end-to-end test for the task-start History refresh.

Why this test exists alongside ``test_task_start_refreshes_history``
-------------------------------------------------------------------

The sibling test proves the agent CALLS ``broadcast`` with
``tasks_updated``; it does not prove the event reaches the WS / UDS
transport every connected chat client subscribes to.

This test records every frame the real ``WebPrinter`` hands to
``_send_to_ws_clients`` (the one chokepoint through which every frame
leaves the daemon for any connected client) and asserts a global
``tasks_updated`` frame is among them while the run's model call is
still held, i.e. before the task finishes.
"""

from __future__ import annotations

import json
import threading
import unittest
from typing import Any

from kiss.server.server import AgentServer
from kiss.server.web_server import Payload, WebPrinter
from kiss.tests.server.test_task_start_refreshes_history import HeldRunCase


class _FrameRecordingPrinter(WebPrinter):
    """Real :class:`WebPrinter` that keeps every frame sent to clients."""

    def __init__(self) -> None:
        super().__init__()
        self.frames: list[str] = []
        self.frames_lock = threading.Lock()

    def _send_to_ws_clients(self, data: Payload, tab_id: str = "", about: str = "") -> None:
        if isinstance(data, str):  # not a replay slot
            with self.frames_lock:
                self.frames.append(data)
        super()._send_to_ws_clients(data, tab_id, about)

    def tasks_updated(self) -> list[dict[str, Any]]:
        """Return the ``tasks_updated`` frames sent so far, decoded."""
        with self.frames_lock:
            events = [json.loads(raw) for raw in self.frames]
        return [e for e in events if e.get("type") == "tasks_updated"]


class TestTaskStartWsTransportDeliversTasksUpdated(HeldRunCase):
    """Starting a task MUST queue a ``tasks_updated`` WS frame for delivery."""

    def test_tasks_updated_frame_sent_to_ws_clients_at_task_start(self) -> None:
        """While the agent is RUNNING, a global ``tasks_updated`` JSON
        frame must already have been queued for WS / UDS delivery."""
        printer = _FrameRecordingPrinter()
        self.start_held_run(AgentServer(printer=printer), "tab-tx", "transport-level start refresh")

        tasks_updated = printer.tasks_updated()
        assert tasks_updated, (
            "No ``tasks_updated`` frame was queued for WS/UDS delivery while "
            "the task was running, so real browser windows would not refresh "
            "the History sidebar until the task ENDS."
        )
        assert any(not e.get("taskId") for e in tasks_updated), (
            "tasks_updated frame must be a GLOBAL broadcast (taskId='' or "
            f"absent) so every connected client refreshes. Got: {tasks_updated}"
        )


if __name__ == "__main__":
    unittest.main()
