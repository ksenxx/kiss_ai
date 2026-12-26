# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A run that ends with ``finish(success=False)`` must be a failed task
in the history panel, not only on its chat tab.

The chat tab strip reads ``success === false`` off the terminal event,
while the CHATS panel (task row and chat header) reads the daemon's
``failed`` flag, which used to come from the ``result`` text alone.  A
``finish(success=False)`` run keeps its HTML summary as the result
text, so the panel showed a green tick next to a task the tab strip
showed as a red cross (seen with ``/machine add ksen@host``, whose
usage error is reported through ``success=False``).

The tests run a real ``AgentServer`` and the real agent against a local
OpenAI-compatible endpoint whose only answer is a ``finish`` tool call
with the scripted verdict, then assert the ``getHistory`` session
carries ``failed: True`` and the ``failed`` tag; a ``success: true``
run through the same path stays successful.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

import pytest

from kiss.agents.sorcar import persistence as th
from kiss.core.models import model_info
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import clear_tab_states
from kiss.tests.server.parallel_agent_harness import (
    CapturePrinter,
    IsolatedKissHome,
    StandInModelServer,
    join_task_threads,
    tool_call_response,
)

_TAB = "tab-verdict-failed"
_MODEL = "verdict-failed-local-model"
_WAIT_S = 90.0
_SUMMARY = "<p>Expected <code>add &lt;name&gt; &lt;address&gt; [password]</code>.</p>"


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch) -> Iterator[IsolatedKissHome]:
    """Isolated ``KISS_HOME`` (private history) with a private model registry."""
    monkeypatch.setenv("KISS_DISABLE_TASK_CLASSIFIER", "1")
    isolated = IsolatedKissHome("kiss-verdict-failed-")
    try:
        isolated.write_config()
        monkeypatch.setattr(
            model_info, "USER_MY_MODELS_PATH", isolated.kiss_home / "MY_MODELS.json",
        )
        clear_tab_states(_TAB)
        yield isolated
    finally:
        clear_tab_states(_TAB)
        isolated.cleanup()


def _run(home: IsolatedKissHome, prompt: str, success: str) -> dict[str, Any]:
    """Run *prompt* on a model that finishes with *success*; return its history session."""
    lock = threading.Lock()
    requests: list[dict[str, Any]] = []

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        with lock:
            requests.append(request)
        return tool_call_response(
            "finish", {"success": success, "summary_in_html": _SUMMARY},
        )

    endpoint = StandInModelServer(respond)
    try:
        error = model_info.save_custom_model(
            _MODEL, endpoint=endpoint.url, api_key="kiss-test-key",
        )
        assert error is None, error
        printer = CapturePrinter()
        server = AgentServer(printer=printer)
        server._cmd_run({
            "type": "run",
            "tabId": _TAB,
            "prompt": prompt,
            "workDir": str(home.repo),
            "model": _MODEL,
            "useWorktree": False,
            "autoCommit": False,
            "useWebTools": False,
            "classifyTasks": False,
        })
        stragglers = join_task_threads(_WAIT_S)
        assert not stragglers, f"task threads still alive after {_WAIT_S}s: {stragglers}"
        assert requests, "the agent never called the model"
        server._handle_command({"type": "getHistory"})
    finally:
        endpoint.stop()
        model_info.delete_custom_model(_MODEL)
    histories = printer.events_of_type("history")
    assert len(histories) == 1, histories
    sessions: list[dict[str, Any]] = [
        s for s in histories[0]["sessions"] if s["title"] == prompt
    ]
    assert len(sessions) == 1, histories[0]["sessions"]
    return sessions[0]


def _stored(task_id: str) -> tuple[str, int]:
    """The persisted ``result`` text and ``success`` flag of *task_id*."""
    row = th._get_db().execute(
        "SELECT result, success FROM task_history WHERE id = ?", (task_id,),
    ).fetchone()
    return row["result"], row["success"]


def test_finish_success_false_is_failed_in_history(home: IsolatedKissHome) -> None:
    session = _run(home, "report a usage error", "false")
    assert session["failed"] is True
    assert "failed" in session["tags"]
    assert _stored(session["task_id"]) == (_SUMMARY, 0)


def test_finish_success_true_is_not_failed_in_history(home: IsolatedKissHome) -> None:
    session = _run(home, "finish successfully", "true")
    assert session["failed"] is False
    assert "failed" not in session["tags"]
    assert _stored(session["task_id"]) == (_SUMMARY, 1)
