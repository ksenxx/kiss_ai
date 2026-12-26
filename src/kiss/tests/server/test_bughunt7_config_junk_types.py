# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 7: junk-typed config values must not poison the daemon.

Two untrusted sources feed the configuration dict:

* the ``saveConfig`` command payload of any connected client, and
* the user-editable ``~/.kiss/config.json`` (via ``load_config``).

Iteration 6 fixed only ``max_budget`` (BUG-6G-3).  Every OTHER key was
still consumed without type validation:

* ``saveConfig`` with a non-string ``config.work_dir`` (e.g. a list)
  assigned the raw value to the daemon-global ``self.work_dir`` — the
  exact corruption class fixed for the *top-level* ``workDir`` field in
  BUG-6E-1 — and persisted it to ``config.json``.
* A non-string ``custom_endpoint`` (e.g. ``123`` from a hand-edited
  config.json) made ``get_custom_model_entry`` raise
  ``AttributeError: 'int' object has no attribute 'rstrip'`` out of
  ``_get_models``.  The per-message transport containment keeps the
  connection alive but the ``models`` reply is silently dropped — the
  model picker stays dead in EVERY window, on EVERY reconnect, until
  the user hand-repairs config.json.  ``build_model_config`` in
  ``task_runner`` raises the same way, failing every task run.
* ``custom_headers`` as a JSON list (a natural hand-edit for a
  "one per line" setting) raised ``AttributeError: 'list' object has
  no attribute 'splitlines'`` the same way.

Fix: ``user_config.sanitize_config`` coerces every DEFAULTS-keyed
value to its expected type (falling back to the default); applied in
``load_config``, ``save_config`` and ``_cmd_save_config``.
"""

from __future__ import annotations

import json
import unittest
from typing import Any

import pytest

from kiss.core import user_config
from kiss.core.user_config import load_config
from kiss.tests.server.conftest import make_capturing_server

# The shared config.json is restored after each test by the autouse
# ``_isolated_shared_config`` fixture of tests/conftest.py.
pytestmark = pytest.mark.usefixtures("clean_registry")


def _write_config(data: dict[str, Any]) -> None:
    """Hand-edit the session-shared config.json to exactly *data*."""
    user_config.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    user_config.CONFIG_PATH.write_text(json.dumps(data))


class TestSaveConfigJunkTypes(unittest.TestCase):
    """``saveConfig`` payloads with junk-typed values must be neutralised."""

    def test_junk_work_dir_does_not_corrupt_daemon_work_dir(self) -> None:
        server, _ = make_capturing_server()
        original = server.work_dir
        server._handle_command(
            {"type": "saveConfig", "config": {"work_dir": [1, 2]}},
        )
        self.assertEqual(server.work_dir, original)
        self.assertIsInstance(load_config()["work_dir"], str)

    def test_junk_endpoint_not_persisted_and_models_still_reply(self) -> None:
        server, events = make_capturing_server()
        server._handle_command(
            {"type": "saveConfig", "config": {"custom_endpoint": 123}},
        )
        self.assertEqual(load_config()["custom_endpoint"], "")
        self.assertIn("models", [e.get("type") for e in events])

    def test_junk_remote_password_not_persisted(self) -> None:
        """``saveConfig`` never touches the password, junk or not."""
        server, _ = make_capturing_server()
        server._handle_command(
            {
                "type": "saveConfig",
                "config": {
                    "remote_password": 123456,
                },
            },
        )
        cfg = load_config()
        self.assertEqual(cfg["remote_password"], "")


class TestHandEditedConfigJunkTypes(unittest.TestCase):
    """Junk types hand-edited into config.json must not break readers."""

    def test_get_models_survives_non_string_custom_endpoint(self) -> None:
        _write_config({"custom_endpoint": 123})
        server, events = make_capturing_server()
        events.clear()
        server._handle_command({"type": "getModels"})
        self.assertIn("models", [e.get("type") for e in events])

    def test_get_models_survives_list_custom_headers(self) -> None:
        _write_config({
            "custom_endpoint": "http://localhost:9/v1",
            "custom_headers": ["Authorization: Bearer x"],
        })
        server, events = make_capturing_server()
        events.clear()
        server._handle_command({"type": "getModels"})
        models_events = [e for e in events if e.get("type") == "models"]
        self.assertEqual(len(models_events), 1)
        names = [m["name"] for m in models_events[0]["models"]]
        self.assertIn("custom/v1", names)

    def test_load_config_sanitizes_defaults_keys_only(self) -> None:
        _write_config({
            "work_dir": 7,
            "last_model": None,
            "use_web_browser": 1,
            "tunnel_token": ["keep", "me"],
        })
        cfg = load_config()
        self.assertEqual(cfg["work_dir"], "")
        self.assertEqual(cfg["last_model"], "")
        self.assertIs(cfg["use_web_browser"], True)
        self.assertEqual(cfg["tunnel_token"], ["keep", "me"])

