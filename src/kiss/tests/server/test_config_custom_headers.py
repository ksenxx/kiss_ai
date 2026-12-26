# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here


"""Server-only tests extracted from the channel tests (whose remaining
cases live in ``kiss.tests.agents.third_party_agents.test_100pct_branch_coverage``).

Moved here because their full dependency closure touches only
kiss.core, kiss.agents.sorcar and kiss.server (task: relocate
core+sorcar+server-only test methods to tests/server).
"""


from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kiss.tests.server.conftest import make_capturing_server


class TestCmdSaveConfigHandlesHeaders(unittest.TestCase):
    """_cmd_save_config persists custom_headers and they appear in configData."""

    def setUp(self) -> None:
        import kiss.core.user_config as vc
        from kiss.core import config as config_module

        self._orig_dir = vc.CONFIG_DIR
        self._orig_path = vc.CONFIG_PATH
        self._tmpdir = tempfile.mkdtemp()
        vc.CONFIG_DIR = Path(self._tmpdir)
        vc.CONFIG_PATH = Path(self._tmpdir) / "config.json"
        self._orig_default_config = config_module.DEFAULT_CONFIG
        config_module.DEFAULT_CONFIG = config_module.Config()

    def tearDown(self) -> None:
        import kiss.core.user_config as vc
        from kiss.core import config as config_module

        config_module.DEFAULT_CONFIG = self._orig_default_config
        vc.CONFIG_DIR = self._orig_dir
        vc.CONFIG_PATH = self._orig_path
        import shutil

        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_save_config_persists_headers(self) -> None:
        from kiss.core.user_config import load_config

        server, events = make_capturing_server()
        server._handle_command({
            "type": "saveConfig",
            "config": {
                "custom_headers": "X-Test:123\nAuth:Bearer abc",
                "max_budget": 100,
            },
            "apiKeys": {},
        })

        cfg = load_config()
        assert cfg["custom_headers"] == "X-Test:123\nAuth:Bearer abc"

        types = [e["type"] for e in events]
        assert "error" not in types, events
        assert types.count("configData") == 1
        assert "models" in types
        config_msg = next(e for e in events if e["type"] == "configData")
        assert config_msg["config"]["custom_headers"] == "X-Test:123\nAuth:Bearer abc"
