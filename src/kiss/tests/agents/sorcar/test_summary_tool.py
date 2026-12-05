# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for SorcarAgent's no-op ``summary`` tool.

Feature: the agent may periodically summarize what it did in the last
6 steps by calling ``summary(description=...)``, as requested by the
SYSTEM.md instructions.  The tool lives on the base ``SorcarAgent``
toolset (so every subclass, including ``ChatSorcarAgent``, exposes
it).  The tool itself does nothing (the chat page reacts to the
``tool_call`` event by nesting and collapsing the preceding panels —
covered by the jsdom suite in
``src/kiss/webapp/test/summaryToolCollapse.test.js``; outside
the chat page the call is a harmless no-op).

There is deliberately NO mechanical enforcement of the every-5-steps
cadence: ``ChatSorcarAgent`` installs no ``tool_call_guard`` and no
``pre_step_hook`` for summaries (the hardwired gate that once rejected
every other tool call on steps divisible by 5 has been removed).

This module verifies the Python side end-to-end:

* the ``summary`` tool function is a no-op returning an empty string;
* ``SorcarAgent`` (and therefore ``ChatSorcarAgent``) registers the tool;
* ``ChatSorcarAgent`` leaves ``tool_call_guard`` / ``pre_step_hook``
  as the plain inherited attributes — no summary gate, no reminder
  hook, no rejection of other tools;
* the generic ``KISSAgent._execute_tool`` blocked-dispatch path (still
  used by ``SorcarAgent._block_finish_when_user_message_pending``)
  keeps working: a guard-blocked tool is not executed and its printed
  ``tool_result`` event carries ``is_error=True``.

The Settings sheet's "Show/hide summaries" check box (config key
``summaries``, on by default) turns the summaries off: real
``SorcarAgent`` runs against the scripted local model server then get
no ``summary`` tool and no rule that asks for one, whether the daemon's
setting or the run's project says so.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar import projects
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.sorcar_agent import SorcarAgent, summary
from kiss.core import config as config_module
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.user_config import apply_config_to_env, load_config
from kiss.tests.agents.seas.sea_contract import system_message, tool_names
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve


def test_summary_tool_is_noop() -> None:
    """Calling the tool performs no action and returns an empty result."""
    assert summary("Did six things, then six more.") == ""


def test_sorcar_agent_registers_summary_tool() -> None:
    """The base SorcarAgent toolset must include the ``summary`` tool."""
    agent = SorcarAgent("summary-tool-registration-base")
    agent._use_web_tools = False
    tools = agent._get_tools()
    names = [getattr(t, "__name__", "") for t in tools]
    assert "summary" in names
    tool = tools[names.index("summary")]
    assert tool("one. two. three. four. five.") == ""


def test_chat_agent_registers_summary_tool() -> None:
    """ChatSorcarAgent inherits the ``summary`` tool from SorcarAgent."""
    agent = ChatSorcarAgent("summary-tool-registration")
    agent._use_web_tools = False
    tools = agent._get_tools()
    names = [getattr(t, "__name__", "") for t in tools]
    assert "summary" in names
    tool = tools[names.index("summary")]
    assert tool("one. two. three. four. five.") == ""


def test_no_hardwired_summary_enforcement() -> None:
    """ChatSorcarAgent carries no summary gate or reminder hook.

    The enforcement machinery (``_summary_tool_guard``,
    ``_summary_reminder_hook``, ``_SUMMARY_GATE_REJECTION`` and the
    ``tool_call_guard`` / ``pre_step_hook`` property overrides) was
    removed: a fresh agent exposes the plain inherited attributes with
    their ``None`` defaults, plain assignment round-trips (the class no
    longer intercepts it with a delegating setter), and the module
    exports none of the old enforcement symbols.
    """
    import kiss.agents.sorcar.chat_sorcar_agent as mod

    for symbol in (
        "_SUMMARY_GATE_REJECTION",
        "_summary_tool_guard",
        "_summary_reminder_hook",
    ):
        assert not hasattr(mod, symbol)
        assert not hasattr(ChatSorcarAgent, symbol)
    for attr in ("tool_call_guard", "pre_step_hook"):
        assert not isinstance(getattr(ChatSorcarAgent, attr, None), property)

    agent = ChatSorcarAgent("no-summary-enforcement")
    # A never-run agent has no instance attributes yet (RelentlessAgent
    # assigns them in _reset() at run() time); with the property
    # overrides gone, reads no longer return bound gate methods.
    assert getattr(agent, "tool_call_guard", None) is None
    assert getattr(agent, "pre_step_hook", None) is None
    tmpdir = tempfile.mkdtemp(prefix="kiss_no_enforcement_")
    try:
        agent._reset(None, None, None, None, tmpdir, None)
        assert agent.tool_call_guard is None
        assert agent.pre_step_hook is None
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    def guard(name: str, args: dict[str, Any]) -> str | None:
        """Sample guard used to prove plain assignment round-trips.

        Args:
            name: The tool name (unused).
            args: The tool arguments (unused).

        Returns:
            Always ``None`` (allow).
        """
        del name, args
        return None

    agent.tool_call_guard = guard
    assert agent.tool_call_guard is guard
    agent.tool_call_guard = None
    assert agent.tool_call_guard is None


# --- "Show/hide summaries": the ``summaries`` switch -------------------------

_RULES_HEADING = "## Periodic Activity Summaries"


def _first_request(tmp_path: Path, tool_profile: str = "") -> dict[str, Any]:
    """Run a real ``SorcarAgent`` for one scripted step; return the request the model got."""
    with serve([finish_body("<p>ok</p>", prompt_tokens=500)]) as (url, requests):
        result = SorcarAgent("summaries-switch").run(
            prompt_template="Say ok.",
            model_name=MODEL,
            work_dir=str(tmp_path),
            max_steps=2,
            max_budget=1.0,
            model_config={"base_url": url, "api_key": "local"},
            use_memory=False,
            verbose=False,
            web_tools=False,
            tool_profile=tool_profile,
        )
    assert yaml.safe_load(result)["success"] is True
    return requests[0]


def test_summaries_on_offers_the_tool_and_states_its_rule(tmp_path: Path) -> None:
    """The default: the model is offered ``summary`` and told when to call it."""
    assert DEFAULT_CONFIG.summaries is True
    request = _first_request(tmp_path)
    assert "summary" in tool_names(request)
    assert _RULES_HEADING in system_message(request)


def test_summaries_off_sends_the_model_nothing_about_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off, the request carries no ``summary`` tool and no rule about one.

    The sections around the removed one are intact, so only the
    summary rules went.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "summaries", False)
    request = _first_request(tmp_path)
    assert "summary" not in tool_names(request)
    system = system_message(request)
    assert "Periodic Activity Summaries" not in system
    assert "summary(" not in system and "summary tool" not in system
    before, after = system.split("## Voice Interaction", 1)
    assert before.rstrip().endswith("resume the task in a new context.")
    assert after.startswith(" — talk tool")


def test_a_restricted_profile_promises_no_summary_tool_when_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``control`` group is ``summary`` and ``set_model``: off, only the second is listed."""
    profile = "shell+control"
    on = _first_request(tmp_path, profile)
    assert {"summary", "set_model"} <= tool_names(on)
    monkeypatch.setattr(DEFAULT_CONFIG, "summaries", False)
    off = _first_request(tmp_path, profile)
    assert tool_names(off) == tool_names(on) - {"summary"}
    note = system_message(off).split(f"# Restricted tool profile: {profile}", 1)[1]
    names = note.split("plus finish: ", 1)[1].split(".", 1)[0]
    listed = {part.strip() for part in names.split(",")}
    assert listed == tool_names(off) - {"finish"}


def test_a_projects_setting_turns_summaries_off_for_its_own_runs(tmp_path: Path) -> None:
    """A project that overrides the setting runs without summaries; other runs keep them.

    The overlay is filled the way ``TaskRunner`` fills it for a task of
    a chat in a project: from what the project stores.
    """
    stored = projects.settings_overrides({"summaries": False}, load_config(), {})
    assert stored == {"summaries": False}
    with config_module.run_overlay() as overlay:
        overlay.update(projects.overlay_fields(stored))
        assert "summary" not in tool_names(_first_request(tmp_path))
    assert "summary" in tool_names(_first_request(tmp_path))
    # A project that says what the product says stores nothing.
    assert projects.settings_overrides({"summaries": True}, load_config(), {}) == {}


def test_the_saved_setting_is_what_every_run_of_the_process_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``saveConfig`` and daemon start apply ``summaries`` like the other switches."""
    for field in (
        "max_budget", "claude_code_use_subscription", "codex_use_subscription",
        "tool_output_compaction", "summaries",
    ):
        monkeypatch.setattr(DEFAULT_CONFIG, field, getattr(DEFAULT_CONFIG, field))
    config = load_config()
    assert config["summaries"] is True
    apply_config_to_env(config | {"summaries": False})
    assert DEFAULT_CONFIG.summaries is False
    apply_config_to_env(config)
    assert DEFAULT_CONFIG.summaries is True
