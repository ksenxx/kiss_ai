# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A ``<task>/xxx text</task>`` steering message runs the SEA ``xxx`` after the task.

A ``<task>`` block typed while a task runs is queued and, once the task
ends, the subtask loop ran it as a plain subtask of the same run: a
``/xxx text`` block reached the model verbatim and the SEA ``xxx`` was
never invoked.  A queued command now runs as the tab's next run, which
goes through the slash-command pipeline (``TaskRunner._apply_sea``),
and the follow-ups queued after it keep their order.

All real: a ``RemoteAccessServer`` on its local endpoint, a registered
user SEA whose ``prompt()`` marks the task it is given, and a stand-in
model endpoint that holds the first request until the steering messages
are queued and records every request.
"""

from __future__ import annotations

import textwrap
import threading
import time
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import sea_commands
from kiss.server import agent_state
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    LocalDaemonTestCase,
    StandInModelServer,
    finish_response,
)
from kiss.tests.server.test_task_runner_early_return_followups import (
    _last_user_message,
    _LocalClient,
)

_MARK_SEA = textwrap.dedent(
    """
    from kiss.agents.seas.base.base_sea import BaseSea


    class Sea(BaseSea):
        def description(self):
            \"\"\"Mark the task.\"\"\"
            return "Marks the task."

        def prompt(self, task):
            \"\"\"Prefix the task with the SEA's marker.\"\"\"
            return "MARKED-BY-SEA " + task
    """
)


class _HoldingEndpoint:
    """Stand-in model endpoint: holds the first request until released, records all.

    ``expired`` is set when the hold ended on its own, after a fail-safe
    longer than any test's whole orchestration: the steering messages
    were then not queued while the first request was held.
    """

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.release = threading.Event()
        self.expired = False
        self._lock = threading.Lock()
        self.server = StandInModelServer(self._respond)

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.requests.append(request)
            first = len(self.requests) == 1
        if first and not self.release.wait(300):
            self.expired = True
        return finish_response("<p>done</p>")

    def release_first(self) -> None:
        """Let the held first request go on; fail when its hold already timed out."""
        assert not self.expired, "the first model request was answered before it was released"
        self.release.set()

    def user_messages(self) -> list[str]:
        """The text of every request's last user message, oldest first."""
        with self._lock:
            return [_last_user_message(r)[0] for r in self.requests]


class TestQueuedSlashCommandFollowup(LocalDaemonTestCase):
    """``<task>/mark ...</task>`` typed mid-run runs ``/mark`` after the run."""

    home_prefix = "kiss-queued-slash-"

    def setUp(self) -> None:
        # Created first, so its listener stops last: after the task threads are joined.
        self.endpoint = _HoldingEndpoint()
        self.addCleanup(self.endpoint.server.stop)
        super().setUp()
        # The isolated home's SEAS.md goes with the home.
        sea = self.home.tmpdir / "seas" / "mark" / "mark_sea.py"
        sea.parent.mkdir(parents=True)
        sea.write_text(_MARK_SEA, encoding="utf-8")
        (self.home.kiss_home / "SEAS.md").write_text(
            str(sea.parent.parent) + "\n", encoding="utf-8",
        )
        self.addCleanup(reset_sea_registry)
        sea_commands.refresh_registry()
        assert sea_commands.get_command("mark") == sea.resolve()
        self.start_daemon()
        self.client = _LocalClient(Path(self.endpoint_file))
        # LIFO: the held request is let go and the client closed before
        # the task threads are joined and the daemon stops.
        self.addCleanup(self.client.close)
        self.addCleanup(self.endpoint.release.set)

    def _send(self, tab_id: str, prompt: str, **extra: Any) -> None:
        self.client.send({
            **extra,
            "type": "run",
            "prompt": prompt,
            "tabId": tab_id,
            "taskId": f"tok-{tab_id}-{len(self.client.events)}",
            "model": STANDIN_MODEL,
            "modelConfig": self.endpoint.server.model_config,
            "classifyTasks": False,
            "useWebTools": False,
            "workDir": self.repo,
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
        })

    def _wait_for_requests(self, count: int) -> list[str]:
        deadline = time.monotonic() + 60
        while len(self.endpoint.user_messages()) < count:
            if time.monotonic() > deadline:
                raise AssertionError(f"fewer than {count} model calls")
            time.sleep(0.02)
        return self.endpoint.user_messages()

    def test_inner_task_block_of_a_command_stays_its_text(self) -> None:
        """``/mark a <task>/mark b</task> c`` runs ``/mark`` on its whole text."""
        self.endpoint.release.set()
        self._send("inner-block-tab", "/mark explain <task>/mark inner</task> please")
        [text] = self._wait_for_requests(1)
        self.assertIn("MARKED-BY-SEA explain <task>/mark inner</task> please", text)
        # Not one whole block either: no command run, so no marker.
        self._send("stray-close-tab", "<task>/mark x</task> trailing </task>")
        self.assertNotIn("MARKED-BY-SEA", self._wait_for_requests(2)[1])

    def test_queued_command_in_a_subagent_stays_a_subtask(self) -> None:
        """A sub-agent's leftovers are never re-run, so its queued command runs as a subtask."""
        tab_id = "queued-slash-sub-tab"
        self._send(tab_id, "sub first task", parentTaskId="no-such-parent-task")
        self._wait_for_requests(1)
        self._send(tab_id, "<task>/mark in sub</task>")
        state = agent_state.find_by_tab(tab_id)
        deadline = time.monotonic() + 30
        while state is None or state.queued_followup_tasks != ["/mark in sub"]:
            if time.monotonic() > deadline:
                raise AssertionError("the follow-up was never queued")
            time.sleep(0.02)
            state = agent_state.find_by_tab(tab_id)
        self.endpoint.release_first()
        texts = self._wait_for_requests(2)
        self.assertIn("/mark in sub", texts[1])
        self.assertNotIn("MARKED-BY-SEA", texts[1])

    def test_queued_command_runs_its_sea_in_order(self) -> None:
        """A plain follow-up, ``/mark``, a later follow-up: each in turn, ``/mark`` as its SEA."""
        tab_id = "queued-slash-tab"
        self._send(tab_id, "first task")
        self._wait_for_requests(1)
        steering = (
            "<task>plain follow-up</task>",
            "<task>/mark hello from steering</task>",
            "<task>after mark</task>",
        )
        self._send(tab_id, f"{steering[0]}\n{steering[1]}")
        self.client.wait_for("prompt", tab_id, text=f"{steering[0]}\n{steering[1]}")
        self._send(tab_id, steering[2])
        self.client.wait_for("prompt", tab_id, text=steering[2])
        self.endpoint.release_first()
        markers = (
            "first task", "plain follow-up", "MARKED-BY-SEA hello from steering", "after mark",
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and (
            len(self.endpoint.user_messages()) < 4
            or sum(not e["running"] for e in self.client.matching("status", tab_id)) < 2
        ):
            time.sleep(0.05)
        # A subtask's prompt recaps the earlier ones, so the message a
        # request is for is the marker that appears last in it.
        received = [
            max(markers, key=text.rfind) for text in self.endpoint.user_messages()
        ]
        self.assertEqual(
            received, list(markers),
            "BUG: the queued /mark follow-up did not run its SEA, or ran out of order",
        )
        # The first run (with the plain follow-up), then the /mark run
        # (with the follow-up queued after it).
        self.assertEqual(
            [e["running"] for e in self.client.matching("status", tab_id)],
            [True, False, True, False],
        )
