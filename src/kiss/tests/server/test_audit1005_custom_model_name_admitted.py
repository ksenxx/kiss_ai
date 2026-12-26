"""A settings-panel custom model with its own endpoint runs under any name.

``AgentServer._get_models`` lists every ``~/.kiss/MY_MODELS.json`` entry
that carries an endpoint, so a user can pick ``my-local-llama`` served
by a local OpenAI-compatible server.  ``_run_task_inner`` then admitted
the run only when the model was in ``get_available_models()`` — the
bundled catalog filtered by configured vendor keys — and refused the
pick with "No model available.  Set at least one API key in the
environment." although the run never needs a vendor key: the entry's
``base_url`` bypasses provider routing in ``model_info.model``.  Past
that gate the run still died at its first LLM call: ``MODEL_INFO`` is
built once at import, so the daemon had no pricing for the new name
(``calculate_cost`` raised) until a restart; ``_lookup_model_info`` now
falls back to the current ``MY_MODELS.json`` for names outside the
loaded catalog.

The run here goes through the real ``_cmd_run`` -> task runner ->
``ChatSorcarAgent`` chain against a local stand-in endpoint (no
mocks); the classifier is disabled so the one request is the agent's.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.core.kiss_error import KISSError
from kiss.core.models import model_info
from kiss.server.server import AgentServer
from kiss.tests.conftest import install_cli_script
from kiss.tests.server.parallel_agent_harness import (
    CapturePrinter,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
)
from kiss.tests.server.test_audit1005_classifier_custom_endpoint import model_home, wait_idle

_TAB = "tab-a1005-custom-model-name"
_MODEL = "audit1005-local-llama"
_SUMMARY = "<p>audit1005 custom-named model finished</p>"


class _Endpoint:
    """A stand-in endpoint recording the requests it receives."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.server = StandInModelServer(self._respond)

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.requests.append(request)
        return finish_response(_SUMMARY)


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch) -> Iterator[IsolatedKissHome]:
    """Isolated ``KISS_HOME`` whose ``MY_MODELS.json`` is private, classifier off."""
    with model_home(
        monkeypatch, "kiss-audit1005-custom-name-", _TAB, classifier=False,
    ) as isolated:
        yield isolated


def _run_results(command: dict[str, Any]) -> list[dict[str, Any]]:
    """Run *command* through a real ``AgentServer``; return its ``result`` events.

    A task thread that outlives the bound of :func:`wait_idle` fails the test.
    """
    printer = CapturePrinter()
    AgentServer(printer=printer)._cmd_run(command)
    wait_idle()
    return printer.events_of_type("result")


def test_custom_named_model_with_endpoint_runs(home: IsolatedKissHome) -> None:
    """A MY_MODELS entry under a non-catalog name is admitted and runs at its endpoint."""
    endpoint = _Endpoint()
    try:
        error = model_info.save_custom_model(
            _MODEL, endpoint=endpoint.server.url, api_key="kiss-test-key",
        )
        assert error is None, error
        # The running process prices the new name at once (zero-priced
        # registry entry) although the loaded catalog does not list it
        # and the vendor-key filter excludes it: the endpoint admits it.
        assert _MODEL not in model_info.MODEL_INFO
        assert model_info.calculate_cost(_MODEL, 1000, 1000) == 0.0
        assert _MODEL not in model_info.get_available_models()
        results = _run_results({
            "type": "run",
            "tabId": _TAB,
            "prompt": "run me on my own endpoint",
            "workDir": str(home.repo),
            "model": _MODEL,
            "useWorktree": False,
            "autoCommit": False,
            "useWebTools": False,
            "classifyTasks": False,
        })
        assert len(results) == 1, results
        assert "No model available" not in str(results[0].get("text")), results
        assert _SUMMARY in str(results[0].get("text")), results
        assert [r.get("model") for r in endpoint.requests] == [_MODEL], endpoint.requests
        assert "run me on my own endpoint" in json.dumps(endpoint.requests[0]["messages"])
    finally:
        endpoint.server.stop()
        model_info.delete_custom_model(_MODEL)
        with pytest.raises(KISSError):
            model_info.calculate_cost(_MODEL, 1, 1)


def test_unpriced_name_with_explicit_endpoint_is_still_refused(home: IsolatedKissHome) -> None:
    """An endpoint alone does not admit a name nothing can price.

    Without catalog or registry metadata the first LLM call would die in
    ``calculate_cost``; the gate refuses up front and the endpoint is
    never called.
    """
    endpoint = _Endpoint()
    try:
        results = _run_results({
            "type": "run",
            "tabId": _TAB,
            "prompt": "never sent",
            "workDir": str(home.repo),
            "model": "audit1005-unregistered",
            "modelConfig": {"base_url": endpoint.server.url, "api_key": "k"},
            "useWorktree": False,
            "autoCommit": False,
            "useWebTools": False,
            "classifyTasks": False,
        })
        assert len(results) == 1, results
        assert results[0]["success"] is False
        assert "No model available" in str(results[0]["text"])
        assert endpoint.requests == []
    finally:
        endpoint.server.stop()


_CODEX_FINISHES = """\
import json
import os
import pathlib
import sys

sys.stdin.read()
pathlib.Path(os.environ["KISS_TEST_ARGV_FILE"]).write_text(json.dumps(sys.argv[1:]))
call = {"name": "finish", "arguments": {"success": True, "summary_in_html": "<p>alias ran</p>"}}
text = "Done.\\n" + json.dumps({"tool_calls": [call]})
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": text}}))
usage = {"input_tokens": 5, "cached_input_tokens": 0, "output_tokens": 1}
print(json.dumps({"type": "turn.completed", "usage": usage}), flush=True)
"""


def _result_text(home: IsolatedKissHome, model: str) -> str:
    """Run one task on *model* through the daemon and return its result text."""
    results = _run_results({
        "type": "run",
        "tabId": _TAB,
        "prompt": "review the change",
        "workDir": str(home.repo),
        "model": model,
        "useWorktree": False,
        "autoCommit": False,
        "useWebTools": False,
        "classifyTasks": False,
    })
    assert len(results) == 1, results
    return str(results[0].get("text"))


def test_unlisted_effort_alias_runs_where_its_level_is_applied(
    home: IsolatedKissHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``codex/gpt-6-astra-xhigh`` (the ccxbestrouter reviewer) is no catalog key.

    The gate refused this effort alias ("No model available") although its
    base model was available.  It runs GPT-6 Astra at ``xhigh`` effort through
    the (stand-in) Codex CLI, priced by the base's entry: a name the catalog
    cannot price fails the run at its first ``calculate_cost``.  A ``cc/``
    alias of a model before Claude 5 stays refused: its effort ladder is
    partial and the catalog lists every level it accepts
    (``model_info.claude_alias_level``).  So does an alias that only a
    registry entry without prices names: admitted on its base, its first
    call was sent and then could not be billed.
    """
    for cli in ("claude", "codex"):
        install_cli_script(tmp_path / cli, f"#!{sys.executable}\n{_CODEX_FINISHES}")
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    argv_file = tmp_path / "argv.json"
    monkeypatch.setenv("KISS_TEST_ARGV_FILE", str(argv_file))
    cc_alias = next(
        f"{name}-xhigh"
        for name in model_info.get_available_models()
        if name.startswith("cc/") and f"{name}-xhigh" not in model_info.MODEL_INFO
    )
    assert "No model available" in _result_text(home, cc_alias)
    assert not argv_file.exists()
    unpriced = {"alias_of": "cc/claude-opus-5-6", "thinking": "high"}
    model_info.USER_MY_MODELS_PATH.write_text(json.dumps({"cc/claude-opus-5-99-high": unpriced}))
    assert model_info._strip_thinking_alias("cc/claude-opus-5-99-high") == "cc/claude-opus-5-6"
    assert "cc/claude-opus-5-6" in model_info.get_available_models()
    assert "No model available" in _result_text(home, "cc/claude-opus-5-99-high")
    assert not argv_file.exists()
    model_info.USER_MY_MODELS_PATH.unlink()
    assert "codex/gpt-6-astra-xhigh" not in model_info.MODEL_INFO
    assert "<p>alias ran</p>" in _result_text(home, "codex/gpt-6-astra-xhigh")
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert argv[argv.index("-m") + 1] == "gpt-6-astra"
    assert 'model_reasoning_effort="xhigh"' in argv
