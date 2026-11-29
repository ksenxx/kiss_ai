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

import threading
import time
from pathlib import Path
from typing import Any

import pytest

import kiss.core.user_config as user_config
from kiss.agents.sorcar import persistence as sorcar_persistence
from kiss.agents.sorcar.persistence import _load_default_model
from kiss.core.models.model_info import get_available_models
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import (
    requires_anthropic_api_key,
    requires_gemini_api_key,
)
from kiss.tests.persistence_helpers import close_db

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
    """Redirect the Sorcar SQLite DB to a per-test temp file."""
    orig_kiss_dir = sorcar_persistence._KISS_DIR
    orig_db_path = sorcar_persistence._DB_PATH
    test_dir = tmp_path / "sorcar_db_dir"
    test_dir.mkdir()
    sorcar_persistence._KISS_DIR = test_dir
    sorcar_persistence._DB_PATH = test_dir / "history.db"
    close_db()
    yield
    close_db()
    sorcar_persistence._KISS_DIR = orig_kiss_dir
    sorcar_persistence._DB_PATH = orig_db_path


def _persisted_task_models() -> list[str]:
    """Return the ``model`` column of every task_history row, oldest first."""
    conn = sorcar_persistence._get_db()
    rows = conn.execute(
        "SELECT model FROM task_history ORDER BY timestamp ASC, rowid ASC"
    ).fetchall()
    return [str(model or "") for (model,) in rows]


def _make_server() -> tuple[AgentServer, list[dict[str, Any]]]:
    """Spin up a real :class:`AgentServer` whose broadcasts land in a list."""
    server = AgentServer()
    events: list[dict[str, Any]] = []
    lock = threading.Lock()
    original_broadcast = server.printer.broadcast

    def capture(event: dict[str, Any]) -> None:
        with lock:
            events.append(dict(event))
        original_broadcast(event)

    server.printer.broadcast = capture  # type: ignore[assignment]
    return server, events


class _ModelSampler:
    """Polls the live agent's ``model_name`` while a task runs.

    ``_run_task`` disposes ``state.agent`` when the task ends, so the
    only way to observe which model the task actually ran on is to
    sample the live agent (and its inner per-session executor) while
    the run is in flight.  Real LLM round-trips take seconds, so a
    2 ms poll cannot miss the model that served them.
    """

    def __init__(self, state: agent_state.AgentState) -> None:
        """Start sampling *state*'s live agent on a daemon thread.

        Args:
            state: The task's agent state whose ``agent`` should be
                sampled.
        """
        self._state = state
        self.samples: set[str] = set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        """Record every distinct model name the live agent exposes."""
        while not self._stop.is_set():
            agent = self._state.agent
            if agent is not None:
                name = getattr(agent, "model_name", "")
                if name:
                    self.samples.add(name)
                executor = getattr(agent, "_current_executor", None)
                if executor is not None:
                    model = getattr(executor, "model", None)
                    if model is not None:
                        self.samples.add(model.model_name)
            time.sleep(0.002)

    def stop(self) -> set[str]:
        """Stop sampling and return the collected model names."""
        self._stop.set()
        self._thread.join(timeout=5)
        return self.samples


@requires_anthropic_api_key
@requires_gemini_api_key
class TestSetModelDoesNotLeakIntoNextChatPageTask:
    """Mid-task ``set_model`` must never change the picker/global model."""

    def setup_method(self) -> None:
        agent_state.agent_states.clear()

    def teardown_method(self) -> None:
        agent_state.agent_states.clear()

    @pytest.mark.slow
    def test_next_task_runs_on_picker_model(self, tmp_path: Any) -> None:
        """Task 2 in the same chat page runs on the picker's model A."""
        available = get_available_models()
        assert MODEL_A in available, f"{MODEL_A} not available"
        assert MODEL_B in available, f"{MODEL_B} not available"

        user_config.save_config({"default_model": MODEL_A})
        server, events = _make_server()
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
        sampler1 = _ModelSampler(state)
        server._run_task(cmd1)
        samples1 = sampler1.stop()

        assert MODEL_B in samples1, (
            f"set_model to {MODEL_B} never took effect in task 1; "
            f"observed models: {sorted(samples1)}; events tail: "
            f"{[e.get('type') for e in events][-20:]}"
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
        sampler2 = _ModelSampler(state2)
        server._run_task(cmd2)
        samples2 = sampler2.stop()

        assert MODEL_A in samples2, (
            f"task 2 never ran on the picker model {MODEL_A}; "
            f"observed models: {sorted(samples2)}"
        )
        assert MODEL_B not in samples2, (
            f"task 2 ran on {MODEL_B}, which task 1's set_model "
            "switched to — the mid-task model change leaked into the "
            "next task in the same chat page"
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

    def setup_method(self) -> None:
        agent_state.agent_states.clear()

    def teardown_method(self) -> None:
        agent_state.agent_states.clear()

    def test_persisted_model_is_launch_model(self, tmp_path: Any) -> None:
        """A run that switches to model B must still be recorded as A."""
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent

        available = get_available_models()
        assert MODEL_A in available, f"{MODEL_A} not available"
        assert MODEL_B in available, f"{MODEL_B} not available"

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
            assert "success" in result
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
