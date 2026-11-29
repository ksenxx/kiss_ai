# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: the model picker of a new chat shows the default model.

A new chat starts with no model of its own.  ``newChat`` answers with
``showWelcome``, whose ``model`` is the default model: the Settings
sheet's "Default model" (``default_model`` in ``config.json``), else the
model picked last under the releases that stored one (``last_model``),
else ``$KISS_MODEL``, else the catalog's model, re-read for every new
chat.  A source that names a model the daemon does not offer is passed
over for the next one.  A model picked in another chat is that chat's
alone and is not what a new chat shows.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Generator
from pathlib import Path

import pytest

from kiss.core import config as config_module
from kiss.core.models import model_info
from kiss.core.models.model_info import get_default_model
from kiss.core.user_config import load_config, save_config
from kiss.server.server import AgentServer
from kiss.tests.persistence_helpers import close_db

_OFFERED = (
    "fresh-model", "model-B", "picked-before-the-update", "the-default", "the-environments-model",
)
"""The custom models of the tests' ``MY_MODELS.json``.

The daemon offers them whatever credentials the environment has.
"""


@pytest.fixture(autouse=True)
def _isolate_db(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Point persistence at a temp dir so tests don't touch real data."""
    import kiss.agents.sorcar.persistence as pm
    import kiss.core.user_config as vc

    close_db()
    tmpdir = tempfile.mkdtemp()
    monkeypatch.setattr(pm, "_KISS_DIR", type(pm._KISS_DIR)(tmpdir))
    monkeypatch.setattr(pm, "_DB_PATH", type(pm._DB_PATH)(os.path.join(tmpdir, "history.db")))
    cfg_path = os.path.join(tmpdir, "config.json")
    monkeypatch.setitem(vars(vc), "CONFIG_DIR", Path(tmpdir))
    monkeypatch.setitem(vars(vc), "CONFIG_PATH", Path(cfg_path))
    my_models = Path(tmpdir) / "MY_MODELS.json"
    endpoint = {"endpoint": "http://127.0.0.1:9/v1"}
    my_models.write_text(json.dumps(dict.fromkeys(_OFFERED, endpoint)))
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", my_models)
    yield
    close_db()


def _make_server() -> tuple[AgentServer, list[dict]]:
    """Create a AgentServer with broadcast capture (no stdout)."""
    server = AgentServer()
    events: list[dict] = []
    lock = threading.Lock()

    def capture(event: dict) -> None:
        with lock:
            events.append(event)
        with server.printer._lock:
            server.printer._record_event(event)

    server.printer.broadcast = capture  # type: ignore[assignment]
    return server, events


def _new_chat(server: AgentServer, events: list[dict], tab_id: str) -> str:
    """Start a new chat in *tab_id*; return the model its ``showWelcome`` names."""
    events.clear()
    server._handle_command({"type": "newChat", "tabId": tab_id})
    (welcome,) = [e for e in events if e.get("type") == "showWelcome"]
    return str(welcome.get("model"))


class TestNewChatModelPicker:
    """A new chat shows the default model, not the model picked in another chat."""

    def test_show_welcome_names_the_default_model_not_the_last_pick(self) -> None:
        """Picks in one chat change neither the default nor what a new chat shows."""
        save_config({"default_model": "the-default"})
        server, events = _make_server()

        for tab in ("tab-1", "tab-2"):
            server._handle_command({"type": "openTab", "tabId": tab})
        for model in ("model-A", "model-B"):
            server._handle_command({"type": "selectModel", "model": model, "tabId": "tab-1"})

        assert server._tab_model("tab-1") == "model-B"
        config = load_config()
        assert (config["default_model"], config["last_model"]) == ("the-default", "")
        assert _new_chat(server, events, "tab-2") == "the-default"
        assert server.tab_registry.picks("tab-2") == ("", ""), "a new chat has no pick of its own"
        assert server._tab_model("tab-2") == "the-default"

    def test_a_new_chat_reads_the_default_stored_since_the_daemon_started(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The default is re-read for every new chat.

        Where the sheet stored none, the retired ``last_model`` stands
        in, then ``$KISS_MODEL``, then the catalog's model.  A source
        that names a model the daemon does not offer (one an update
        dropped from the catalog, a custom model since removed) is
        passed over for the next one: it was shown, and the chat's
        tasks then ended at "No model available under the name".
        """
        # With a credential the catalog's model is one the daemon offers.
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "sk-ant-a-test-key")
        monkeypatch.setenv("KISS_MODEL", "the-environments-model")
        server, events = _make_server()
        assert server._default_model == "the-environments-model"

        for stored, shown in (
            ({"last_model": "picked-before-the-update"}, "picked-before-the-update"),
            ({"default_model": "fresh-model"}, "fresh-model"),
            ({"default_model": "dropped-by-the-update"}, "picked-before-the-update"),
            ({"last_model": "dropped-as-well"}, "the-environments-model"),
            ({"default_model": "", "last_model": "picked-before-the-update"},
             "picked-before-the-update"),
            ({"last_model": ""}, "the-environments-model"),
        ):
            save_config(stored)
            assert _new_chat(server, events, "tab-new") == shown
            assert server._tab_model("tab-new") == shown
        monkeypatch.setenv("KISS_MODEL", "offered-by-no-daemon")
        assert _new_chat(server, events, "tab-new") == get_default_model()
        monkeypatch.delenv("KISS_MODEL")
        assert _new_chat(server, events, "tab-new") == get_default_model()
        assert get_default_model() in model_info.MODEL_INFO, "the catalog's own model"

    def test_new_chat_in_a_tab_drops_the_tabs_pick(self) -> None:
        """The chat a tab starts anew follows the defaults; the other tabs keep their picks."""
        save_config({"default_model": "model-B"})
        server, events = _make_server()
        for tab in ("tab-1", "tab-2"):
            server._handle_command({"type": "openTab", "tabId": tab})
            server._handle_command({"type": "selectModel", "model": "model-A", "tabId": tab})

        assert _new_chat(server, events, "tab-1") == "model-B"
        picks = {tab: server.tab_registry.picks(tab)[1] for tab in ("tab-1", "tab-2")}
        assert picks == {"tab-1": "", "tab-2": "model-A"}
