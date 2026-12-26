# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The live ``set_model`` suites' shared harness.

``test_multihop_model_switching_sorcar.py`` and
``test_openrouter_models_sorcar.py`` drive a SorcarAgent executor's live
model through the real ``set_model`` tool.  Both import the two autouse
fixtures below (they apply to the importing module only) and build their
executor with :func:`live_agent_with_set_model`.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import kiss.core.user_config as user_config
from kiss.agents.sorcar import persistence as sorcar_persistence
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.models.model_info import MODEL_INFO
from kiss.core.models.model_info import model as model_factory
from kiss.core.models.openai_compatible_model import (
    OpenAICompatibleBase,
    OpenAICompatibleModel,
)
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.tests.conftest import executor_of
from kiss.tests.core.models.test_multihop_model_switching import _run_tool_turn, reveal_secret
from kiss.tests.persistence_helpers import close_db

# The system prompt of the chains whose last model recalls every secret.
MEMORY_GAME_PROMPT = (
    "We will play a memory game across this conversation. Follow each instruction exactly."
)


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path) -> Iterator[None]:
    """Redirect user_config writes to a temp directory."""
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
def isolated_sorcar_db(tmp_path: Path) -> Iterator[None]:
    """Redirect the sorcar SQLite DB to a temp file for each test."""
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


def expected_transport_class(name: str) -> type[OpenAICompatibleBase]:
    """Return the adapter class the factory must build for *name*.

    Catalog entries carrying the live-verified ``use_responses_api`` flag
    are built as the v2 Responses adapter; everything else stays on the
    Chat Completions v1 adapter.

    Args:
        name: A model name of an OpenAI-compatible provider.
    """
    info = MODEL_INFO.get(name)
    if info is not None and info.use_responses_api is True:
        return OpenAICompatibleModel2
    return OpenAICompatibleModel


def live_agent_with_set_model(
    model_name: str,
    model_config: dict[str, Any] | None = None,
    system_prompt: str = "You are a terse assistant.",
) -> tuple[Any, Any]:
    """Build a SorcarAgent's executor holding a live *model_name*, plus the set_model tool.

    Mirrors exactly how a running executor holds the model: routed through
    the real ``model()`` factory, initialized (client built), with a tools
    schema cached against a real function map holding ``reveal_secret``.

    Args:
        model_name: Model for the agent's initial live model.
        model_config: Optional config for the initial model (e.g. a
            user-explicit ``reasoning_effort`` or ``use_responses_api``).
        system_prompt: The system prompt the model is initialized with.

    Returns:
        ``(executor, set_model)`` — the executor and the agent's real
        ``set_model`` tool.
    """
    sorcar: Any = SorcarAgent("set-model-live")
    sorcar._use_web_tools = False
    set_model = next(t for t in sorcar._get_tools() if getattr(t, "__name__", "") == "set_model")
    agent: Any = executor_of(sorcar)
    agent.model = model_factory(model_name, model_config=model_config)
    agent.model_name = model_name
    agent.model.initialize(system_prompt)
    agent.function_map = {"reveal_secret": reveal_secret}
    agent._cached_tools_schema = agent.model._build_openai_tools_schema(agent.function_map)
    return agent, set_model


def start_memory_game() -> tuple[Any, Any]:
    """Return a gpt-4o executor and its set_model tool after a live turn revealing secret 1.

    The first hop every live chain starts with.
    """
    agent, set_model = live_agent_with_set_model("gpt-4o", system_prompt=MEMORY_GAME_PROMPT)
    assert isinstance(agent.model, expected_transport_class("gpt-4o"))
    _run_tool_turn(
        agent.model,
        "Call the reveal_secret tool with index 1, then state the secret word you received.",
        1,
    )
    return agent, set_model


def switch(agent: Any, set_model: Any, model_name: str) -> None:
    """Call the real ``set_model`` tool and verify the swap landed.

    Args:
        agent: The executor whose live model is being swapped.
        set_model: The ``set_model`` tool of its SorcarAgent.
        model_name: The model to switch to.
    """
    old_schema = agent._cached_tools_schema
    result = set_model(model_name)
    assert f"to {model_name}" in result, result
    assert agent.model_name == model_name
    assert agent.model.model_name == model_name
    assert agent._cached_tools_schema is not old_schema
    names = {
        entry["function"]["name"]
        for entry in agent._cached_tools_schema
        if isinstance(entry, dict) and "function" in entry
    }
    assert "reveal_secret" in names
