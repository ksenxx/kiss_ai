# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for: budget limit, custom endpoint+key, web browser toggle,
and API key setup/deletion in the configuration panel.

Split out of ``tests/server/test_features_integration.py``: these methods
depend only on ``kiss.core`` (``KISSAgent``, ``kiss_error``,
``user_config``, ``config``), so they belong in ``tests/core`` per the
placement invariants.  The methods that exercise
``kiss.agents.sorcar.sorcar_agent`` or ``kiss.server.server`` remain in
``tests/server``, importing the shared fixture below.

Each test uses real HTTP servers, real file I/O, and real objects —
no mocks, patches, fakes, or test doubles (except monkeypatch for env
isolation, which is not a test double).
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any

import pytest

import kiss.core.user_config as user_config
from kiss.core import config as config_module
from kiss.core import key_store
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.user_config import (
    API_KEY_ENV_VARS,
    api_keys_env_path,
    load_config,
    save_api_key,
    save_config,
)
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer


@pytest.fixture(autouse=True)
def _restore_default_config():
    """Restore the DEFAULT_CONFIG binding after every test.

    ``save_config``/``save_api_key`` trigger
    ``user_config._refresh_config`` which rebinds
    ``kiss.core.config.DEFAULT_CONFIG`` from the (test-redirected)
    config file; without restoration the rebound object leaks into
    later test modules and breaks
    their default-value assertions.
    """
    saved = config_module.DEFAULT_CONFIG
    snapshot = dict(saved.model_copy(deep=True).__dict__)
    yield
    for _k, _v in snapshot.items():
        setattr(saved, _k, _v)
    config_module.DEFAULT_CONFIG = saved


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the home folder, ``$KISS_HOME`` and the settings files at a temp dir.

    ``HOME`` and ``USERPROFILE`` are both redirected: ``Path.home()`` reads
    the latter on Windows, so the shell-RC files a key is saved to are the
    temp tree's there too, never the user's.
    """
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("KISS_HOME", str(fake_home / ".kiss"))
    monkeypatch.setitem(vars(user_config), "CONFIG_DIR", fake_home / ".kiss")
    monkeypatch.setitem(vars(user_config), "CONFIG_PATH", fake_home / ".kiss" / "config.json")
    assert Path.home() == fake_home
    return fake_home


def _tool_call_response(name: str, arguments: str, tokens: int) -> dict[str, Any]:
    """An OpenAI chat completion calling *name*, billed *tokens* input and output tokens."""
    return {
        "id": f"chatcmpl-{name}",
        "object": "chat.completion",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{name}",
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": tokens,
            "completion_tokens": tokens,
            "total_tokens": 2 * tokens,
        },
    }


_FINISH = Reply(json_body=_tool_call_response("finish", '{"result": "done"}', 10))
# A non-finish tool call with huge token usage: it blows any small budget.
_EXPENSIVE = Reply(json_body=_tool_call_response("noop", "{}", 500_000))


def _finishes(request: Request) -> Reply:
    """Scripted responder: always a ``finish`` tool call."""
    return _FINISH


def _expensive(request: Request) -> Reply:
    """Scripted responder: always the expensive ``noop`` tool call."""
    return _EXPENSIVE


def noop() -> str:
    """No-op."""
    return "ok"


class TestBudgetLimitRealHTTP:
    """Budget exceeded through real HTTP agent loop."""

    def test_tiny_budget_raises(self) -> None:
        """Agent stops with KISSError when cost exceeds max_budget."""
        agent = KISSAgent("budget-feat")
        with ScriptedOpenAIServer(_expensive, joined=True) as server:
            with pytest.raises(KISSError, match="budget exceeded"):
                agent.run(
                    model_name="gpt-4o-mini",
                    prompt_template="Call noop.",
                    tools=[noop],
                    is_agentic=True,
                    max_steps=50,
                    max_budget=0.01,
                    verbose=False,
                    model_config={"base_url": server.base_url, "api_key": "k"},
                )
        assert agent.budget_used > 0.01

    def test_large_budget_allows_finish(self) -> None:
        """Agent finishes normally when budget is sufficient."""
        with ScriptedOpenAIServer(_finishes, joined=True) as server:
            result = KISSAgent("budget-ok").run(
                model_name="gpt-4o-mini",
                prompt_template="Finish.",
                is_agentic=True,
                max_steps=10,
                max_budget=10.0,
                verbose=False,
                model_config={"base_url": server.base_url, "api_key": "k"},
            )
        assert result == "done"


class TestCustomEndpointRealHTTP:
    """Agent uses the custom base_url and api_key from model_config."""

    def test_custom_endpoint_receives_request(self) -> None:
        """Real HTTP request goes to the custom endpoint URL."""
        with ScriptedOpenAIServer(_finishes, joined=True) as server:
            result = KISSAgent("custom-ep").run(
                model_name="gpt-4o-mini",
                prompt_template="Finish.",
                is_agentic=True,
                max_steps=5,
                max_budget=10.0,
                verbose=False,
                model_config={
                    "base_url": server.base_url,
                    "api_key": "sk-custom-secret-key",
                },
            )
            requests = list(server.requests)
        assert result == "done"
        assert requests
        assert requests[-1].headers.get("authorization", "") == "Bearer sk-custom-secret-key"


class TestWebBrowserToggle:
    """use_web_browser config persistence (web-tool wiring is in tests/server)."""

    def test_config_use_web_browser_false_saved_and_loaded(self, isolated_home: Path) -> None:
        """use_web_browser=False persists through save/load cycle."""
        save_config({"use_web_browser": False})
        cfg = load_config()
        assert cfg["use_web_browser"] is False


def _clear_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset every API key variable, so that the end of *monkeypatch* restores each.

    ``setenv`` first: a ``delenv`` of a variable that is not set records
    nothing to undo, and a key a test then saves would outlive it.
    """
    for key in API_KEY_ENV_VARS:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)


class TestApiKeySetupAndDeletion:
    """Full lifecycle: save key → verify → overwrite → verify replaced."""

    @pytest.fixture(autouse=True)
    def _isolate(self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SHELL", "/bin/zsh")
        _clear_api_keys(monkeypatch)

    def test_save_api_key_sets_env_and_store(self) -> None:
        """Saving a key writes the canonical store AND sets os.environ."""
        save_api_key("GEMINI_API_KEY", "gem-test-123")
        assert os.environ["GEMINI_API_KEY"] == "gem-test-123"
        assert (
            f"export GEMINI_API_KEY={shlex.quote('gem-test-123')}"
            in key_store.read(api_keys_env_path().parent)
        )

    def test_overwrite_key_replaces_in_store(self) -> None:
        """Saving a new value for an existing key replaces the old one."""
        save_api_key("OPENAI_API_KEY", "old-val")
        save_api_key("OPENAI_API_KEY", "new-val")
        content = key_store.read(api_keys_env_path().parent)
        assert "old-val" not in content
        assert f"export OPENAI_API_KEY={shlex.quote('new-val')}" in content
        assert os.environ["OPENAI_API_KEY"] == "new-val"

    def test_multiple_keys_independent(self) -> None:
        """Saving/deleting one key doesn't affect others."""
        save_api_key("GEMINI_API_KEY", "gem-val")
        save_api_key("OPENAI_API_KEY", "oai-val")
        content = key_store.read(api_keys_env_path().parent)
        assert "gem-val" in content
        assert "oai-val" in content
        save_api_key("GEMINI_API_KEY", "gem-new")
        content = key_store.read(api_keys_env_path().parent)
        assert "gem-new" in content
        assert "oai-val" in content

    def test_a_key_saved_where_none_was_set_is_gone_afterwards(self) -> None:
        """The key a test saves leaves the process with the test, also when it was unset."""
        assert "ANTHROPIC_API_KEY" not in os.environ
        with pytest.MonkeyPatch.context() as mp:
            _clear_api_keys(mp)
            save_api_key("ANTHROPIC_API_KEY", "ant-val")
            assert os.environ["ANTHROPIC_API_KEY"] == "ant-val"
        assert "ANTHROPIC_API_KEY" not in os.environ
