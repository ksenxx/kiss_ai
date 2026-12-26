# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 3: malformed attachment kills the task thread (BUG-D).

``_run_task_inner`` decoded every attachment with
``base64.b64decode(att.get("data", ""))`` BEFORE its big try block.
``_run_task`` wraps the inner call in try/finally with **no except**,
so a malformed attachment (invalid base64, or a non-dict list entry)
raised ``binascii.Error`` / ``AttributeError`` straight out of the
task thread: the user saw the spinner stop (the finally's
``status running: false``) with no result or error event and nothing
persisted.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, cast

from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.server import agent_state
from kiss.tests.server.conftest import make_capturing_server

# A known model on an endpoint of its own passes the run's model check
# whatever API keys the host has; the stubbed ``run`` never calls it.
_MODEL = {"model": "gpt-4o-mini", "modelConfig": {"base_url": "http://127.0.0.1:9/v1"}}


class _Raised:
    """Run a callable, keeping what it raised (instead of ``threading.excepthook``)."""

    def __init__(self) -> None:
        self.error: BaseException | None = None

    def run(self, call: Any, *args: Any) -> None:
        """Call ``call(*args)`` and record the exception it raises, if any."""
        try:
            call(*args)
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            self.error = exc


class TestBadAttachment(unittest.TestCase):
    """A malformed attachment must not raise out of ``_run_task``."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-bughunt3-att-")
        self.server, self.events = make_capturing_server()

        self._parent_class = cast(Any, SorcarAgent.__mro__[1])
        self._original_run = self._parent_class.run
        self.run_calls: list[dict[str, Any]] = []
        calls = self.run_calls

        def stub_run(self_agent: object, **kwargs: object) -> str:
            calls.append(dict(kwargs))
            return "success: true\nsummary: ok\n"

        self._parent_class.run = stub_run

    def tearDown(self) -> None:
        self._parent_class.run = self._original_run
        agent_state.agent_states.clear()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_malformed_attachments_do_not_kill_task_thread(self) -> None:
        work_dir = str(Path(self.tmpdir) / "plain")
        Path(work_dir).mkdir()
        self.server._run_task({
            "type": "run",
            "prompt": "bughunt3 bad attachment task",
            "tabId": "att-tab",
            "workDir": work_dir,
            "useWorktree": False,
            "autoCommit": False,
            **_MODEL,
            "attachments": [
                {"data": "%%%not-b64%%%", "mimeType": "image/png"},
                "not-a-dict",
                {"data": "aGk=", "mimeType": "text/plain"},
            ],
        })
        finals = [
            e for e in self.events
            if e.get("type") == "status" and e.get("running") is False
        ]
        assert finals, "missing final status running=False broadcast"
        assert self.run_calls, f"the run never reached the agent: {self.events!r}"
        atts = self.run_calls[0].get("attachments")
        assert atts is not None
        atts_list = cast("list[Any]", atts)
        assert len(atts_list) == 1, (
            f"expected only the valid attachment, got {atts_list!r}"
        )
        assert atts_list[0].data == b"hi"

    def test_threading_excepthook_not_triggered(self) -> None:
        work_dir = str(Path(self.tmpdir) / "plain2")
        Path(work_dir).mkdir()
        raised = _Raised()
        thread = threading.Thread(
            target=raised.run,
            args=(self.server._run_task, {
                "type": "run",
                "prompt": "bughunt3 bad attachment threaded",
                "tabId": "att-tab-2",
                "workDir": work_dir,
                "useWorktree": False,
                "autoCommit": False,
                **_MODEL,
                "attachments": [{"data": "%%%not-b64%%%", "mimeType": "x"}],
            }),
            daemon=True,
        )
        thread.start()
        thread.join(timeout=60)
        if thread.is_alive():
            # Stop it and wait before tearDown restores ``run`` and
            # removes the workspace the run still works in.
            self.server._handle_command({"type": "stop", "tabId": "att-tab-2"})
            thread.join(timeout=30)
            self.fail(f"the task thread never ended (alive after a stop: {thread.is_alive()})")
        assert raised.error is None, (
            f"BUG: task thread died with unhandled exception: {raised.error!r}"
        )
        assert self.run_calls, f"the run never reached the agent: {self.events!r}"


if __name__ == "__main__":
    unittest.main()
