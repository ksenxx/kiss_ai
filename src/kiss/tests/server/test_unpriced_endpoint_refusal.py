# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A run refused because nothing prices its model says so, not "set an API key".

The Settings sheet's custom endpoint (``custom_endpoint`` of ``config.json``)
is listed in the model picker as ``custom/<last part of the address>``.  A
run is costed by a ``MY_MODELS.json`` entry of that name, and without one
the task runner refuses the run, as ``calculate_cost`` would raise at its
first call.  The refusal read "No model available.  Set at least one API key
in the environment." (or, with another provider usable, "configure its
provider (API key or CLI)"), although the endpoint and its key are set and
only the registry entry is missing, or is there without its context length.

The runs here go through the real ``_cmd_run`` -> task runner chain; the
endpoint is a local stand-in server, which the refused run never calls.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.core import config as config_module
from kiss.core.models import codex_model, model_info
from kiss.core.user_config import get_custom_model_entry, load_config
from kiss.server.server import AgentServer
from kiss.tests.conftest import IS_WINDOWS, install_cli_script
from kiss.tests.server.parallel_agent_harness import (
    CapturePrinter,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
)
from kiss.tests.server.test_audit1005_classifier_custom_endpoint import model_home, wait_idle

_TAB = "tab-unpriced-endpoint-refusal"
_SUMMARY = "<p>the settings' endpoint answered</p>"
_CREDENTIALS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
)


class _Endpoint:
    """A stand-in endpoint that records the requests it receives."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.server = StandInModelServer(self._respond)

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.requests.append(request)
        return finish_response(_SUMMARY)


@pytest.fixture
def endpoint() -> Iterator[_Endpoint]:
    """A running stand-in endpoint, stopped after the test."""
    served = _Endpoint()
    try:
        yield served
    finally:
        served.server.stop()


@pytest.fixture
def bin_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The one folder on ``PATH``: it holds git (the home is a repository) and no model CLI.

    Windows starts ``git.exe`` only, which runs from its own folder
    only: that folder (Git for Windows keeps nothing else in it) stays
    on ``PATH`` there, behind the one returned.
    """
    folder = tmp_path / "bin"
    folder.mkdir()
    git = shutil.which("git")
    assert git is not None
    if IS_WINDOWS:
        monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{Path(git).parent}")
    else:
        (folder / "git").symlink_to(git)
        monkeypatch.setenv("PATH", str(folder))
    monkeypatch.setattr(codex_model, "_UI_CANDIDATE_PATHS", ())
    return folder


@pytest.fixture
def home(
    monkeypatch: pytest.MonkeyPatch, endpoint: _Endpoint, bin_dir: Path
) -> Iterator[IsolatedKissHome]:
    """An isolated home whose settings name *endpoint*; no vendor key is set."""
    for name in _CREDENTIALS:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, name, "")
    with model_home(
        monkeypatch, "kiss-unpriced-endpoint-", _TAB, classifier=False,
        custom_endpoint=endpoint.server.url, custom_api_key="kiss-test-key",
    ) as isolated:
        yield isolated


def _refusal(model: str) -> str:
    """The refusal of a run on *model*, whose endpoint is set and whose price is not."""
    return (
        f'No model available under the name "{model}": its endpoint is set, but'
        " MY_MODELS.json has no complete entry for it (prices and a context length),"
        " so its runs cannot be priced.  Add it as a custom model in the settings,"
        " or complete its entry in that file."
    )


def _result(home: IsolatedKissHome, model: str) -> dict[str, Any]:
    """Run one task on *model* through a real ``AgentServer``; return its one result event."""
    printer = CapturePrinter()
    AgentServer(printer=printer)._cmd_run({
        "type": "run",
        "tabId": _TAB,
        "prompt": "run me on the settings' endpoint",
        "workDir": str(home.repo),
        "model": model,
        "useWorktree": False,
        "autoCommit": False,
        "useWebTools": False,
        "classifyTasks": False,
    })
    wait_idle()
    results = printer.events_of_type("result")
    assert len(results) == 1, results
    return results[0]


@pytest.mark.parametrize("another_provider", [False, True], ids=["only-model", "cli-usable"])
def test_run_on_the_unpriced_settings_endpoint_names_the_missing_entry(
    home: IsolatedKissHome,
    endpoint: _Endpoint,
    bin_dir: Path,
    another_provider: bool,
) -> None:
    """The refusal names the model and the registry entry it lacks; adding the entry runs it.

    With a model CLI on ``PATH`` another provider is usable, which is the
    other wording the refusal had.
    """
    entry = get_custom_model_entry(load_config())
    assert entry is not None and entry["endpoint"] == endpoint.server.url
    listed = entry["name"]
    assert not model_info.is_known_model(listed)
    if another_provider:
        install_cli_script(bin_dir / "claude", "#!/bin/sh\n")
    assert bool(model_info.get_available_models()) is another_provider

    refused = _result(home, listed)

    assert (refused["success"], refused["text"]) == (False, _refusal(listed))
    assert endpoint.requests == []

    # The refusal's first remedy makes the same run go through.
    error = model_info.save_custom_model(
        listed, endpoint=endpoint.server.url, api_key="kiss-test-key",
    )
    assert error is None, error
    try:
        ran = _result(home, listed)
        assert _SUMMARY in str(ran["text"]), ran
        assert [request.get("model") for request in endpoint.requests] == [listed]
    finally:
        model_info.delete_custom_model(listed)


def test_run_on_an_entry_without_a_context_length_names_the_incomplete_entry(
    home: IsolatedKissHome, endpoint: _Endpoint
) -> None:
    """An entry with the endpoint and both rates but no context length prices nothing.

    The settings cannot add the model then (the name is taken), so the
    refusal also says to complete the entry, which makes the run go through.
    """
    entry = get_custom_model_entry(load_config())
    assert entry is not None
    listed = entry["name"]
    incomplete = {
        "endpoint": endpoint.server.url, "api_key": "kiss-test-key",
        "input_price_per_1M": 0.1, "output_price_per_1M": 0.4,
    }
    registry = home.kiss_home / "MY_MODELS.json"
    registry.write_text(json.dumps({listed: incomplete}))
    assert not model_info.is_known_model(listed)
    added = model_info.save_custom_model(
        listed, endpoint=endpoint.server.url, api_key="kiss-test-key",
    )
    assert added is not None and not model_info.is_known_model(listed), added

    refused = _result(home, listed)

    assert (refused["success"], refused["text"]) == (False, _refusal(listed))
    assert endpoint.requests == []

    registry.write_text(json.dumps({listed: {**incomplete, "context_length": 262144}}))
    ran = _result(home, listed)
    assert _SUMMARY in str(ran["text"]), ran
    assert [request.get("model") for request in endpoint.requests] == [listed]
