# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Live end-to-end test: mid-task ``set_model`` must not leak globally.

Reproduces the chat-page scenario with REAL LLM calls (no mocks):

1. The default model is A (the Settings sheet's "Default model",
   ``default_model`` in ``~/.kiss/config.json``), and the user picks
   model A in the tab's model picker (``_cmd_select_model``).
2. Task 1 runs on the daemon's real task-runner path
   (``_TaskRunnerMixin._run_task``) with model A; the prompt instructs
   the agent to call the ``set_model`` tool to switch itself to model B
   mid-task, then finish.
3. After task 1 the stored ``default_model``, the daemon-wide
   ``_default_model`` (what a new chat's picker shows), and the tab's
   model pick in the tab registry must all still be model A.
4. Task 2 is submitted the way the chat page does it (the frontend
   sends the tab's model); the agent that executes task 2 must run on
   model A, not on the model B that task 1's agent switched itself to.

The agent under test is the production ``ChatSorcarAgent`` that
the task runner allocates on the task's ``AgentState``; both tasks
perform real LLM calls against real provider endpoints (Anthropic for
model A, Gemini for model B).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

import kiss.core.user_config as user_config
from kiss.agents.sorcar import persistence as sorcar_persistence
from kiss.agents.sorcar.persistence import _load_default_model
from kiss.core.models.model_info import get_available_models
from kiss.server.server import AgentServer
from kiss.tests.conftest import (
    requires_anthropic_api_key,
    requires_gemini_api_key,
)
from kiss.tests.persistence_helpers import redirect_db, restore_db
from kiss.tests.server.parallel_agent_harness import CapturePrinter

pytestmark = pytest.mark.usefixtures("clean_registry", "both_models_available")

MODEL_A = "claude-haiku-4-5"
MODEL_B = "gemini-2.5-flash"

TAB_ID = "tab-set-model-live"

TASK_1_PROMPT = (
    "Call the set_model tool exactly once with "
    f"model_name='{MODEL_B}'. After set_model returns, immediately call "
    "finish with success='true' and summary='model switched'. Do not "
    "use any other tool and do not do anything else."
)

TASK_2_PROMPT = (
    "Immediately call finish with success='true' and summary='ok'. "
    "Do not use any other tool and do not do anything else."
)

@pytest.fixture(autouse=True)
def _isolate_config(tmp_path: Path) -> Any:
    """Redirect config writes to a per-test temp directory."""
    orig_dir = user_config.CONFIG_DIR
    orig_path = user_config.CONFIG_PATH
    test_dir = tmp_path / ".kiss"
    test_dir.mkdir()
    user_config.CONFIG_DIR = test_dir
    user_config.CONFIG_PATH = test_dir / "config.json"
    yield
    user_config.CONFIG_DIR = orig_dir
    user_config.CONFIG_PATH = orig_path


@pytest.fixture(autouse=True)
def _isolate_sorcar_db(tmp_path: Path) -> Any:
    """Redirect the Sorcar SQLite DB (and owner marker) to a per-test home."""
    saved = redirect_db(tmp_path / "sorcar_db_dir")
    try:
        yield
    finally:
        restore_db(saved)


@pytest.fixture
def both_models_available() -> None:
    """Fail unless both models of the scenario can be called."""
    available = get_available_models()
    assert MODEL_A in available, f"{MODEL_A} not available"
    assert MODEL_B in available, f"{MODEL_B} not available"


def _persisted_task_models() -> list[str]:
    """Return the ``model`` column of every task_history row, oldest first."""
    conn = sorcar_persistence._get_db()
    rows = conn.execute(
        "SELECT model FROM task_history ORDER BY timestamp ASC, rowid ASC"
    ).fetchall()
    return [str(model or "") for (model,) in rows]


def _run_observed(
    server: AgentServer, printer: CapturePrinter, cmd: dict[str, Any],
) -> list[str]:
    """Run *cmd* to its end; return the models that served its LLM calls.

    ``_run_task`` returns only after the task's terminal event, so every
    ``llm_call`` record (the model that actually served each call) is
    captured by then.  The run must have ended in a successful
    ``task_done``.
    """
    printer.clear()
    server._run_task(cmd)
    ends = printer.events_of_type("task_done")
    assert ends and ends[-1].get("success", True) is True, (
        f"the task did not succeed: {[e.get('type') for e in printer.captured][-20:]}"
    )
    return [str(e["model"]) for e in printer.events_of_type("llm_call")]


@requires_anthropic_api_key
@requires_gemini_api_key
class TestSetModelDoesNotLeakIntoNextChatPageTask:
    """Mid-task ``set_model`` must never change the picker/global model."""

    @pytest.mark.slow
    def test_next_task_runs_on_picker_model(self, tmp_path: Any) -> None:
        """Task 2 in the same chat page runs on the picker's model A."""
        user_config.save_config({"default_model": MODEL_A})
        printer = CapturePrinter()
        server = AgentServer(printer=printer)
        baseline = _persisted_task_models()

        server._handle_command({"type": "openTab", "tabId": TAB_ID})
        server._cmd_select_model({"tabId": TAB_ID, "model": MODEL_A})
        assert server._default_model == MODEL_A
        assert server.tab_registry.picks(TAB_ID)[1] == MODEL_A

        cmd1: dict[str, Any] = {
            "tabId": TAB_ID,
            "prompt": TASK_1_PROMPT,
            "model": MODEL_A,
            "workDir": str(tmp_path),
        }
        state = server._resolve_run_state(cmd1)
        served1 = _run_observed(server, printer, cmd1)

        assert served1[:1] == [MODEL_A] and MODEL_B in served1, (
            f"task 1 did not start on {MODEL_A} and switch to {MODEL_B}; "
            f"models that served its calls: {served1}"
        )

        assert _load_default_model() == MODEL_A, (
            "set_model leaked into the stored default model "
            f"(global config): {_load_default_model()!r}"
        )
        assert server._default_model == MODEL_A, (
            "set_model leaked into the daemon-wide default model "
            f"(what a new chat's picker shows): {server._default_model!r}"
        )
        assert server.tab_registry.picks(TAB_ID)[1] == MODEL_A, (
            "set_model leaked into the tab's selected model: "
            f"{server.tab_registry.picks(TAB_ID)[1]!r}"
        )

        picker_model = server._tab_model(TAB_ID)
        cmd2: dict[str, Any] = {
            "tabId": TAB_ID,
            "prompt": TASK_2_PROMPT,
            "model": picker_model,
            "workDir": str(tmp_path),
        }
        state2 = server._resolve_run_state(cmd2)
        assert state2 is state, (
            "the tab's idle state was not reused for the second run"
        )
        served2 = _run_observed(server, printer, cmd2)

        assert served2 and set(served2) == {MODEL_A}, (
            f"task 2 was not served by the picker model {MODEL_A} alone "
            f"(models that served its calls: {served2}): task 1's "
            "set_model leaked into the next task in the same chat page"
        )

        persisted = _persisted_task_models()[len(baseline):]
        assert persisted == [MODEL_A, MODEL_A], (
            f"persisted task models {persisted} != [{MODEL_A!r}, {MODEL_A!r}]"
        )


@requires_anthropic_api_key
@requires_gemini_api_key
class TestSetModelDoesNotLeakIntoPersistedTaskModel:
    """Direct ``ChatSorcarAgent.run`` (CLI / remote / sub-agent path).

    Unlike chat-page tasks (which pass ``_skip_persistence=True`` and let
    the daemon's task runner persist the launch-time model),
    ``ChatSorcarAgent.run`` persists the task's model itself in its
    ``finally`` block.  A mid-task ``set_model`` mutates
    ``self.model_name``, and that mutated name must NOT be recorded as
    the task's model — the recorded model is what the chat page's
    History sidebar shows and what any global consumer reads.
    """

    def test_persisted_model_is_launch_model(self, tmp_path: Any) -> None:
        """A run that switches to model B must still be recorded as A."""
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent

        # A live LLM occasionally ignores the "call set_model" prompt;
        # retry the run (with a fresh baseline) up to 3 times before
        # concluding that set_model itself is broken.
        agent: ChatSorcarAgent | None = None
        baseline: list[str] = []
        for _attempt in range(3):
            user_config.save_config({"default_model": MODEL_A})
            baseline = _persisted_task_models()

            agent = ChatSorcarAgent("set-model-persist-live")
            result = agent.run(
                prompt_template=TASK_1_PROMPT,
                model_name=MODEL_A,
                work_dir=str(tmp_path),
                web_tools=False,
            )
            assert yaml.safe_load(result).get("success") is True, result
            if agent.model_name == MODEL_B:
                break

        assert agent is not None
        assert agent.model_name == MODEL_B, (
            f"set_model to {MODEL_B} never took effect in 3 attempts; "
            f"agent still on {agent.model_name!r}"
        )

        assert _load_default_model() == MODEL_A, (
            "set_model leaked into the stored default model "
            f"(global config): {_load_default_model()!r}"
        )

        persisted = _persisted_task_models()[len(baseline):]
        assert persisted == [MODEL_A], (
            f"persisted task model {persisted} != [{MODEL_A!r}] — the "
            "mid-task set_model leaked into the task's recorded model"
        )
