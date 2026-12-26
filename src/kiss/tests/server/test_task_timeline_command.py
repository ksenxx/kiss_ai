# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``getTaskTimeline`` answers with the timeline of a task's sub-agents, drawn with no model.

The Timeline line of compact mode asks the daemon for the chart of the
task its tab runs.  Here a real daemon answers the command over a real
link, directly and for a tab bound to a machine (the daemon itself,
registered as ``box``); no mocks.  The chart is checked in
``tests/agents/seas/test_timeline_sea.py``.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from unittest import TestCase

import kiss.agents.sorcar.machines as mach
import kiss.agents.sorcar.persistence as th
import kiss.core.user_config as vc
from kiss.server import sidebar_panels
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.seas.conftest import persist_task
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.conftest import environ, redirect_persistence, restore_persistence
from kiss.tests.server.parallel_agent_harness import run_on_loop, stop_loop

OWNERS = {"user": "", "isOwner": True}
"""What a command carries over a machine's link when the owner of the machine that sends it asks.

The daemons of these tests are signed in nowhere, so their owner has no address.  A command
that names no user is nobody's: the daemon refuses it.
"""

MINUTE = 60_000
SVG_TEXT = "{http://www.w3.org/2000/svg}text"


class TestTaskTimelineCommand(TestCase):
    """``getTaskTimeline`` over a real daemon, directly and forwarded to a machine."""

    def setUp(self) -> None:
        # Each cleanup is registered as what it undoes is set up, so a
        # failing setUp still unwinds it, in reverse order.
        self.tmpdir = Path(tempfile.mkdtemp(prefix="kiss-task-timeline-"))
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        # The machine registry lives under ``$KISS_HOME``.
        self.enterContext(environ(KISS_HOME=str(self.tmpdir / ".kiss")))
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.addCleanup(setattr, vc, "CONFIG_PATH", vc.CONFIG_PATH)
        self.addCleanup(setattr, vc, "CONFIG_DIR", vc.CONFIG_DIR)
        vc.CONFIG_DIR = self.tmpdir / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"
        # A daemon takes a machine that proves its remote password.
        vc.save_config({"remote_password": "pw-box"})
        certfile, keyfile = self.tmpdir / "cert.pem", self.tmpdir / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.loop = asyncio.new_event_loop()
        thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        thread.start()
        self.addCleanup(stop_loop, self.loop, thread)
        # Port 0: the listener takes the port the kernel gives it, read back once bound.
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, certfile=str(certfile), keyfile=str(keyfile),
            url_file=self.tmpdir / "remote-url.json",
            local_endpoint_file=self.tmpdir / "sorcar-local.json",
            work_dir=str(self.tmpdir),
        )
        self.addCleanup(run_on_loop, self.loop, self.server.stop_async(), 60)
        run_on_loop(self.loop, self.server.start_async(), 60)
        # The links to "box" are cached daemon-wide: retire them before the server stops.
        self.addCleanup(mach.close_links)
        self.machine = mach.add_and_introduce(
            "box", f"https://127.0.0.1:{self.server.port}", "pw-box",
        ).machine
        # A task that still runs, with three sub-agents, and one that started none.
        start = int(time.time() * 1000) - 30 * MINUTE
        self.task_id = persist_task("Audit <the> parser", startTs=start, endTs=0)
        helpers = ("Audit section 1", "Audit section 2", "Fix what they found")
        for minute, text in enumerate(helpers):
            persist_task(
                text, result="ok", success=True, parent_task_id=self.task_id,
                startTs=start + minute * MINUTE, endTs=start + (minute + 5) * MINUTE,
            )
        self.plain = persist_task("No helpers", result="done")

    def _ask(self, **fields: Any) -> dict[str, Any]:
        """The daemon's answer to a ``getTaskTimeline`` with *fields*."""
        link = mach.link_for(self.machine)
        return link.request(
            {"type": "getTaskTimeline", "taskId": self.task_id, **OWNERS, **fields}, "taskTimeline",
            timeout=30,
        )

    def _texts(self, reply: dict[str, Any]) -> list[str | None]:
        """The texts of the chart *reply* carries, in document order."""
        return [text.text for text in ET.fromstring(reply["svg"]).iter(SVG_TEXT)]

    def test_the_daemon_draws_the_chart_of_the_task_asked_for(self) -> None:
        reply = self._ask(token="tl-1")
        self.assertEqual(
            {k: reply.get(k) for k in ("taskId", "token")},
            {"taskId": self.task_id, "token": "tl-1"},
        )
        texts = self._texts(reply)
        # The caption holds the task's prompt; the roles are how the task texts open.
        self.assertEqual(texts[:2], [
            f"Task {self.task_id[:8]}: Audit <the> parser",
            "3 sub-agents, one row each, in start order",
        ])
        self.assertEqual(texts[-2:], ["Audit section # (2)", "Fix what they found (1)"])
        # A task that started no sub-agent has no chart, nor has an id of no task.
        for task_id in (self.plain, "0" * 32):
            self.assertEqual(self._ask(taskId=task_id, token="tl-2")["svg"], "")
        # The history database unreadable (a directory in its place): the line
        # still gets its answer, or it would show as loading until its next fetch.
        close_db()
        th._DB_PATH = self.tmpdir / "db-in-the-way"
        th._DB_PATH.mkdir()
        unreadable = self._ask(token="tl-3")
        self.assertEqual(unreadable.get("token"), "tl-3")
        self.assertNotIn("svg", unreadable)
        self.assertIn("Failed to draw the timeline", unreadable["error"])

    def test_a_tab_bound_to_a_machine_is_answered_by_that_machine(self) -> None:
        cmd = {
            "type": "getTaskTimeline", "taskId": self.task_id, "token": "tl-9",
            "machine": "box", "connId": "c1",
        }
        # The forwarder's answer is the machine's, stamped with its name; so is the one the
        # daemon relays when the command of a tab bound to the machine reaches it.
        for reply, token in (
            (sidebar_panels.machine_task_timeline_reply("box", cmd), "tl-9"),
            (self._ask(token="tl-10", machine="box"), "tl-10"),
        ):
            self.assertEqual((reply.get("machine"), reply.get("token")), ("box", token))
            self.assertEqual(self._texts(reply)[1], "3 sub-agents, one row each, in start order")
        # An unknown machine answers with what was asked and the error.
        refused = sidebar_panels.machine_task_timeline_reply("nowhere", cmd)
        self.assertEqual(
            {k: refused.get(k) for k in ("type", "taskId", "token", "machine")},
            {"type": "taskTimeline", "taskId": self.task_id, "token": "tl-9",
             "machine": "nowhere"},
        )
        self.assertIn("error", refused)
        self.assertNotIn("svg", refused)
