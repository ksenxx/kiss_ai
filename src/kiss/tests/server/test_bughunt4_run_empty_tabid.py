# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 4: ``_cmd_run`` with an empty/missing tabId mints a phantom task.

``_cmd_run`` did ``tab_id = cmd.get("tabId", "")`` and then
unconditionally created and registered a running-agent state, broadcast
a ``clear`` event for it, and started a real task thread.  But every
other code path treats an empty tab id as "no tab" — so the phantom
entry could never be stopped, closed, or disposed, and the spawned
task was unstoppable.  A ``run`` command without a usable ``tabId``
must be dropped before any state is registered.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from kiss.server import agent_state
from kiss.tests.server.conftest import clear_agent_states, make_capturing_server

# Should the drop ever break, the run this names is refused before any
# model call, so no provider is ever reached.
_UNKNOWN_MODEL = "bughunt4-no-such-model"


class TestRunEmptyTabId(unittest.TestCase):
    """A ``run`` command without a tabId must be dropped, not started."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-bughunt4-emptytab-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(clear_agent_states)
        self.server, self.events = make_capturing_server()

    def _assert_dropped(self) -> None:
        """The drop is synchronous: ``_cmd_run`` returned with nothing registered."""
        assert not agent_state.agent_states, (
            "BUG: a run command without a tabId registered an AgentState; "
            "empty tab ids are unaddressable, so this entry (and its "
            f"task) can never be stopped or disposed: "
            f"{agent_state.agent_states}"
        )
        clears = [e for e in self.events if e.get("type") == "clear"]
        assert not clears, (
            "BUG: a run command without a tabId broadcast a clear event "
            "and started a task thread for a phantom tab"
        )

    def test_missing_tab_id_is_dropped(self) -> None:
        work_dir = str(Path(self.tmpdir) / "plain")
        Path(work_dir).mkdir()
        self.server._cmd_run({
            "type": "run",
            "prompt": "bughunt4 empty tab id task",
            "workDir": work_dir,
            "useWorktree": False,
            "autoCommit": False,
            "model": _UNKNOWN_MODEL,
        })
        self._assert_dropped()

    def test_explicit_empty_tab_id_is_dropped(self) -> None:
        work_dir = str(Path(self.tmpdir) / "plain2")
        Path(work_dir).mkdir()
        self.server._cmd_run({
            "type": "run",
            "prompt": "bughunt4 explicit empty tab id task",
            "tabId": "",
            "workDir": work_dir,
            "useWorktree": False,
            "autoCommit": False,
            "model": _UNKNOWN_MODEL,
        })
        self._assert_dropped()


if __name__ == "__main__":
    unittest.main()
