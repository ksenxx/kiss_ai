# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 3: empty-tabId commands must not mint phantom state (BUG-E).

``{"type": "newChat"}`` without a ``tabId`` used to create a permanent
registry entry keyed ``""`` that could never be disposed.  In the
task-keyed architecture the equivalent hazard is a phantom ``""`` tab
in the tab registry (which keeps each tab's model pick) or a phantom
entry in ``kiss.server.agent_state.agent_states``.  ``selectModel``
without a ``tabId`` is nobody's pick and changes nothing.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from typing import Any

import kiss.agents.sorcar.persistence as _pm
import kiss.core.user_config as _vc
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.persistence_helpers import close_db


class TestEmptyTabIdPhantom(unittest.TestCase):
    """Empty tabId must not create undisposable per-tab or task state."""

    def setUp(self) -> None:
        close_db()
        self._tmpdir = tempfile.mkdtemp(prefix="kiss-bughunt3-")
        self._saved_paths = (
            _pm._KISS_DIR, _pm._DB_PATH, _vc.CONFIG_DIR, _vc.CONFIG_PATH,
        )
        _pm._KISS_DIR = type(_pm._KISS_DIR)(self._tmpdir)
        _pm._DB_PATH = type(_pm._DB_PATH)(self._tmpdir) / "history.db"
        _vc.CONFIG_DIR = type(_vc.CONFIG_DIR)(self._tmpdir)
        _vc.CONFIG_PATH = type(_vc.CONFIG_PATH)(self._tmpdir) / "config.json"

        self.server = AgentServer()
        self.events: list[dict[str, Any]] = []

        def capture(event: dict[str, Any]) -> None:
            self.events.append(event)

        self.server.printer.broadcast = capture  # type: ignore[assignment]

    def tearDown(self) -> None:
        agent_state.agent_states.clear()
        close_db()
        (
            _pm._KISS_DIR, _pm._DB_PATH, _vc.CONFIG_DIR, _vc.CONFIG_PATH,
        ) = self._saved_paths
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_new_chat_empty_tab_id_creates_no_phantom(self) -> None:
        self.server._handle_command({"type": "newChat"})
        assert self.server.tab_registry.snapshot() == [], (
            'BUG: newChat without tabId minted a phantom "" tab '
            "that _cmd_close_tab can never dispose"
        )
        assert "" not in agent_state.agent_states, (
            'BUG: newChat without tabId minted a phantom "" AgentState'
        )

    def test_select_model_empty_tab_id_creates_no_phantom(self) -> None:
        default = self.server._default_model
        self.server._handle_command({"type": "selectModel", "model": "m-x"})
        assert self.server.tab_registry.snapshot() == [], (
            'BUG: selectModel without tabId minted a phantom "" tab '
            "that _cmd_close_tab can never dispose"
        )
        assert "" not in agent_state.agent_states, (
            'BUG: selectModel without tabId minted a phantom "" AgentState'
        )
        # A pick is a tab's model; one that names no tab is nobody's, and
        # never the default model.
        assert self.server._default_model == default != "m-x"
        # One that names no model is no pick either, and a pick opens no tab.
        self.server._handle_command({"type": "selectModel", "tabId": "tab-1", "model": ""})
        self.server._handle_command({"type": "selectModel", "tabId": "tab-1", "model": "m-x"})
        assert self.server.tab_registry.snapshot() == []
        assert self.server._tab_model("tab-1") == default


if __name__ == "__main__":
    unittest.main()
