# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 8 (group A): partial ``saveConfig`` resets the live max_budget.

``_cmd_save_config`` applied the *incoming payload* to the process
environment via ``apply_config_to_env(cfg)``.  When the payload does
not carry ``max_budget`` (any client that saves a single setting —
e.g. the password-only settings flush), ``apply_config_to_env`` falls
back to ``DEFAULTS['max_budget']`` (100) even though ``config.json``
still holds the user's configured budget: ``save_config`` correctly
preserves the on-disk value (it merges only the keys present in the
payload), so disk and process silently disagree, and every
``cost > max_budget`` check in the daemon now enforces the *default*
budget instead of the user's.  The handler must apply the merged
on-disk config, not the raw payload.
"""

from __future__ import annotations

import json
import unittest

import pytest

from kiss.core import config as core_config
from kiss.core import user_config
from kiss.tests.server.conftest import make_capturing_server

# The shared config.json is restored after each test by the autouse
# ``_isolated_shared_config`` fixture of tests/conftest.py.
pytestmark = pytest.mark.usefixtures("clean_registry")


class TestPartialSaveConfigBudget(unittest.TestCase):
    """A payload without ``max_budget`` must not reset the live budget."""

    def setUp(self) -> None:
        self._cfg_path = user_config.CONFIG_PATH
        saved_budget = core_config.DEFAULT_CONFIG.max_budget
        self.addCleanup(setattr, core_config.DEFAULT_CONFIG, "max_budget", saved_budget)
        self._cfg_path.parent.mkdir(parents=True, exist_ok=True)
        self._cfg_path.write_text(json.dumps({"max_budget": 7}))

    def test_partial_payload_keeps_configured_budget(self) -> None:
        """saveConfig without max_budget keeps the on-disk budget live."""
        server, _ = make_capturing_server()

        server._handle_command(
            {"type": "saveConfig", "config": {"use_web_browser": True}},
        )

        on_disk = json.loads(self._cfg_path.read_text())
        self.assertEqual(on_disk.get("max_budget"), 7)
        self.assertEqual(core_config.DEFAULT_CONFIG.max_budget, 7.0)

    def test_payload_with_budget_still_applies(self) -> None:
        """A payload that DOES carry max_budget updates the live value."""
        server, _ = make_capturing_server()

        server._handle_command(
            {"type": "saveConfig", "config": {"max_budget": 12}},
        )

        self.assertEqual(core_config.DEFAULT_CONFIG.max_budget, 12.0)

