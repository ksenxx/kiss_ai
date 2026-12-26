# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the chat page's settings panel backend.

Each test drives a real :class:`~kiss.server.server.AgentServer` whose
printer is a real ``WebPrinter`` (:class:`WirePrinter`) that records the
JSON it would send its clients, so the events are checked as they
leave the daemon.
"""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any

import pytest

import kiss.core.user_config as user_config
from kiss.core import key_store
from kiss.core.user_config import (
    load_config,
    save_config,
)
from kiss.server.server import AgentServer
from kiss.tests.core.test_user_config import _isolate_config  # noqa: F401
from kiss.tests.server.wire_printer import WirePrinter


class _OwnerWirePrinter(WirePrinter):
    """A :class:`WirePrinter` that also records what goes to the owner's pages.

    A ``models`` list nobody's connection asked for goes out by
    ``broadcast_to_user`` (to the owner alone), which does not pass
    ``_send_to_ws_clients``.
    """

    def _send_to_user(self, user: str, data: str, links: bool = True) -> None:
        """Record the decoded JSON payload *data* instead of sending it."""
        with self._wire_lock:
            self.wire.append(json.loads(data))


def _server() -> tuple[AgentServer, WirePrinter]:
    """Return a real ``AgentServer`` and the printer recording what it sends."""
    printer = _OwnerWirePrinter()
    return AgentServer(printer=printer), printer


def _of_type(printer: WirePrinter, kind: str) -> list[dict[str, Any]]:
    """Return the events of type *kind* that *printer* has sent so far."""
    return [e for e in printer.wire if e["type"] == kind]


class TestCommandHandlerIntegration:
    """Integration tests for getConfig/saveConfig using real AgentServer."""

    def test_get_config_broadcasts_defaults(self) -> None:
        server, printer = _server()
        server._handle_command({"type": "getConfig"})
        cfg_events = _of_type(printer, "configData")
        assert len(cfg_events) == 1
        assert cfg_events[0]["config"]["max_budget"] == 100
        assert cfg_events[0]["config"]["use_web_browser"] is True

    def test_save_config_persists_and_broadcasts(self) -> None:
        server, printer = _server()
        server._handle_command({
            "type": "saveConfig",
            "config": {"max_budget": 25, "use_web_browser": False},
            "apiKeys": {},
        })
        cfg_events = _of_type(printer, "configData")
        assert len(cfg_events) == 1
        assert cfg_events[0]["config"]["max_budget"] == 25
        assert cfg_events[0]["config"]["use_web_browser"] is False
        assert load_config()["max_budget"] == 25

    def test_save_config_with_api_keys(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """saveConfig with API keys writes them to the canonical store and env.

        Keys land in the sealed store of ``$KISS_HOME`` only; the shell RC
        gets a hook sourcing ``api_keys.env``, which loads them from it,
        never a second copy of the key.
        """
        monkeypatch.setenv("SHELL", "/bin/zsh")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server, _ = _server()
        server._handle_command({
            "type": "saveConfig",
            "config": {"max_budget": 100},
            "apiKeys": {"OPENROUTER_API_KEY": "or-key-123"},
        })
        assert os.environ["OPENROUTER_API_KEY"] == "or-key-123"
        assert (
            f"export OPENROUTER_API_KEY={shlex.quote('or-key-123')}"
            in key_store.read(user_config.api_keys_env_path().parent)
        )
        assert "or-key-123" not in user_config.api_keys_env_path().read_text()
        rc_content = (Path.home() / ".zshrc").read_text()
        assert "or-key-123" not in rc_content
        assert '. "$HOME/.kiss/api_keys.env"' in rc_content

    def test_save_config_skips_empty_api_keys(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Empty API key values are not written to shell RC."""
        monkeypatch.setenv("SHELL", "/bin/zsh")
        server, _ = _server()
        server._handle_command({
            "type": "saveConfig",
            "config": {},
            "apiKeys": {"GEMINI_API_KEY": ""},
        })
        rc = Path.home() / ".zshrc"
        assert not rc.exists()

    def test_save_config_refreshes_models(self) -> None:
        """saveConfig triggers a models broadcast."""
        server, printer = _server()
        server._handle_command({
            "type": "saveConfig",
            "config": {"custom_endpoint": "http://localhost:8080/v1"},
            "apiKeys": {},
        })
        model_events = _of_type(printer, "models")
        assert len(model_events) == 1
        names = [m["name"] for m in model_events[0]["models"]]
        assert "custom/v1" in names

    def test_get_config_after_save(self) -> None:
        """getConfig returns the config that was previously saved."""
        server, printer = _server()
        save_config({"max_budget": 77, "remote_password": "pw123"})
        server._handle_command({"type": "getConfig"})
        cfg_events = _of_type(printer, "configData")
        assert cfg_events[0]["config"]["max_budget"] == 77
        # The password hash never leaves the daemon, nor does a plaintext.
        assert cfg_events[0]["config"]["remote_password"] == "pw123"


class TestEndToEndFlows:
    """Full integration flows across multiple functions."""

    def test_custom_model_in_models_list(self) -> None:
        """Custom endpoint config appears in AgentServer._get_models output."""
        save_config({
            "custom_endpoint": "http://localhost:9999/completions",
            "custom_api_key": "ck-test",
        })

        server, printer = _server()
        server._get_models()

        model_events = _of_type(printer, "models")
        assert len(model_events) == 1
        custom_models = [
            m for m in model_events[0]["models"] if m["vendor"] == "Custom"
        ]
        assert len(custom_models) == 1
        assert custom_models[0]["name"] == "custom/completions"
        assert custom_models[0]["api_key"] == "ck-test"

    def test_no_custom_model_without_endpoint(self) -> None:
        """No custom model in list when endpoint is empty."""
        save_config({"custom_endpoint": ""})

        server, printer = _server()
        server._get_models()

        model_events = _of_type(printer, "models")
        assert len(model_events) == 1
        custom_models = [
            m for m in model_events[0]["models"] if m.get("vendor") == "Custom"
        ]
        assert len(custom_models) == 0


class TestGetConfigIncludesApiKeys:
    """Test that getConfig command includes current API keys in the response."""

    def test_get_config_includes_api_keys(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """getConfig broadcast includes apiKeys with current env values."""
        monkeypatch.setenv("GEMINI_API_KEY", "gem-test-val")
        monkeypatch.setenv("OPENAI_API_KEY", "oai-test-val")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        server, printer = _server()
        server._handle_command({"type": "getConfig"})
        cfg_events = _of_type(printer, "configData")
        assert len(cfg_events) == 1
        assert "apiKeys" in cfg_events[0]
        assert cfg_events[0]["apiKeys"]["GEMINI_API_KEY"] == "gem-test-val"
        assert cfg_events[0]["apiKeys"]["OPENAI_API_KEY"] == "oai-test-val"
        assert cfg_events[0]["apiKeys"]["ANTHROPIC_API_KEY"] == ""

    def test_get_config_api_keys_after_save(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """After saving an API key, getConfig returns the updated value."""
        monkeypatch.setenv("SHELL", "/bin/zsh")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        server, printer = _server()
        server._handle_command({
            "type": "saveConfig",
            "config": {"max_budget": 100},
            "apiKeys": {"OPENROUTER_API_KEY": "or-key-saved"},
        })
        printer.wire.clear()
        server._handle_command({"type": "getConfig"})
        cfg_events = _of_type(printer, "configData")
        assert len(cfg_events) == 1
        assert cfg_events[0]["apiKeys"]["OPENROUTER_API_KEY"] == "or-key-saved"


class TestRetiredKeys:
    """A setting that no longer exists must be forgotten, not preserved.

    ``config.json`` is written by every previous release, so removing a
    key from :data:`DEFAULTS` cannot be the whole job: ``load_config``
    overlays whatever the file holds, ``sanitize_config`` deliberately
    lets unknown keys through so genuine extension-owned keys survive,
    and ``save_config`` rewrites the file from its own former contents.
    """

    def _write_legacy_config(self) -> Path:
        """Write a config file as an older release would have left it."""
        path = Path(user_config.CONFIG_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({
                "demo_mode": True,
                "max_budget": 42,
                "tunnel_token": "keep-me",
                "email": "someone@example.com",
            }),
            encoding="utf-8",
        )
        return path

    def test_config_data_reply_omits_a_retired_key(self) -> None:
        """The config the daemon sends every client must not carry it.

        Both getConfig and saveConfig answer with exactly one configData.
        """
        self._write_legacy_config()
        server, printer = _server()
        server._handle_command({"type": "getConfig"})
        replies = _of_type(printer, "configData")
        assert len(replies) == 1, printer.wire
        assert "demo_mode" not in replies[0]["config"]
        assert replies[0]["config"]["max_budget"] == 42
        printer.wire.clear()
        server._handle_command({
            "type": "saveConfig", "config": {"max_budget": 11},
        })
        replies = _of_type(printer, "configData")
        assert len(replies) == 1, printer.wire
        assert "demo_mode" not in replies[0]["config"]
        assert replies[0]["config"]["max_budget"] == 11
