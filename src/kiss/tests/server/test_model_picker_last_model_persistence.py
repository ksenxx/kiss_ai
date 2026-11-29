# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration regression: model picker refresh re-reads the default model of ``config.json``.

A long-running ``kiss-web`` daemon can outlive a browser window.  If the
default model stored in ``~/.kiss/config.json`` changes while that
daemon is alive (the Settings sheet's ``default_model``; the
``last_model`` of the releases that stored the model picked last stands
in while none is set), a freshly loaded chat page asks the daemon for
the model list via ``getModels``.  The reply must select the stored
default rather than the daemon's stale in-memory one, otherwise
reloading the page shows an older default such as ``gpt-5.5`` even
though the user chose a Claude model.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from collections.abc import Generator
from pathlib import Path

import pytest

from kiss.core import config as config_module
from kiss.core.user_config import save_config
from kiss.server.server import AgentServer
from kiss.tests.persistence_helpers import close_db

_API_KEY_NAMES = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
)


@pytest.fixture(autouse=True)
def _isolated_state(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Redirect config/database state and restore API-key environment."""
    import kiss.agents.sorcar.persistence as pm
    import kiss.core.user_config as vc

    saved_env = {name: os.environ.get(name) for name in _API_KEY_NAMES}
    saved_default_config = config_module.DEFAULT_CONFIG
    close_db()
    tmpdir = tempfile.mkdtemp()
    monkeypatch.setattr(pm, "_KISS_DIR", type(pm._KISS_DIR)(tmpdir))
    monkeypatch.setattr(pm, "_DB_PATH", type(pm._DB_PATH)(os.path.join(tmpdir, "history.db")))
    monkeypatch.setitem(vars(vc), "CONFIG_DIR", Path(tmpdir))
    monkeypatch.setitem(
        vars(vc), "CONFIG_PATH", Path(tmpdir) / "config.json",
    )
    try:
        yield
    finally:
        close_db()
        shutil.rmtree(tmpdir, ignore_errors=True)
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        config_module.DEFAULT_CONFIG = saved_default_config


class TestModelPickerLastModelPersistence:
    """Fresh ``getModels`` replies must honor the stored default model."""

    def test_get_models_reloads_the_default_model_changed_after_daemon_start(self) -> None:
        """A daemon started on ``gpt-5.5`` must not keep selecting it
        after ``config.json`` names ``claude-opus-4-8`` as the default.

        The daemon starts on the model the releases before stored as
        picked last (``last_model``), which stands in while no default
        model is set; the Settings sheet's ``default_model`` comes
        before it."""
        for name in _API_KEY_NAMES:
            os.environ.pop(name, None)
        os.environ["OPENAI_API_KEY"] = "test-openai-key"
        os.environ["ANTHROPIC_API_KEY"] = "test-anthropic-key"
        config_module.DEFAULT_CONFIG = config_module.Config()

        save_config({"last_model": "gpt-5.5"})
        server = AgentServer()
        assert server._default_model == "gpt-5.5"

        save_config({"default_model": "claude-opus-4-8"})

        events: list[dict] = []
        lock = threading.Lock()
        orig_broadcast = server.printer.broadcast

        def capture(event: dict) -> None:
            with lock:
                events.append(dict(event))
            orig_broadcast(event)

        server.printer.broadcast = capture  # type: ignore[method-assign]
        server._get_models()

        with lock:
            model_events = [event for event in events if event.get("type") == "models"]
        assert model_events, "Expected a models broadcast"
        event = model_events[-1]
        available = {model["name"] for model in event["models"]}
        assert "claude-opus-4-8" in available
        assert event["selected"] == "claude-opus-4-8", (
            "getModels should re-read config.json default_model on each refresh; "
            f"got selected={event['selected']!r}"
        )

    def test_get_models_selects_custom_model_when_cached_default_is_invalid(
        self,
    ) -> None:
        """When a custom endpoint is the only runnable model, ``getModels``
        must select that custom entry instead of a stale cached default."""
        for name in _API_KEY_NAMES:
            os.environ.pop(name, None)
        saved_path = os.environ.get("PATH", "")
        from kiss.core.models import codex_model as codex_module

        saved_codex_paths = codex_module._UI_CANDIDATE_PATHS
        try:
            os.environ["PATH"] = ""
            codex_module._UI_CANDIDATE_PATHS = ()
            config_module.DEFAULT_CONFIG = config_module.Config()
            save_config({
                "custom_endpoint": "http://localhost:9999/v1",
                "default_model": "stale-unavailable-model",
            })

            server = AgentServer()
            assert server._default_model == "stale-unavailable-model"

            events: list[dict] = []
            lock = threading.Lock()
            orig_broadcast = server.printer.broadcast

            def capture(event: dict) -> None:
                with lock:
                    events.append(dict(event))
                orig_broadcast(event)

            server.printer.broadcast = capture  # type: ignore[method-assign]
            server._get_models()

            with lock:
                model_events = [e for e in events if e.get("type") == "models"]
            assert model_events, "Expected a models broadcast"
            event = model_events[-1]
            available = {model["name"] for model in event["models"]}
            assert available == {"custom/v1"}
            assert event["selected"] == "custom/v1", (
                "custom-only model picker should select the custom model; "
                f"got selected={event['selected']!r}"
            )
        finally:
            os.environ["PATH"] = saved_path
            codex_module._UI_CANDIDATE_PATHS = saved_codex_paths
