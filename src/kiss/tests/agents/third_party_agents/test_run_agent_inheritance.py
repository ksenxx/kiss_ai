# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for what a path-mode ``run_agent`` sub-task inherits.

A ``run_agent`` call that names an SEA path works on the calling
task's project, so the arguments the call leaves empty are filled from the
calling agent the way a ``run_parallel`` child's are
(:func:`kiss.agents.sorcar.agent_dispatch.inherit_from_parent`): model,
same-model model configuration, half of the remaining budget, chat id,
the run's replacement system prompt, appended system-prompt text and
appended prompt text, web-tools and memory settings, and the live Docker
container.  Channel and cron sub-tasks and explicit programmatic callers
(``inherit=False``) inherit nothing.

Every test runs the real dispatch path over the wire to a
:class:`~kiss.tests.agents.third_party_agents.recording_daemon.RecordingDaemon`,
which records the ``run`` command ``daemon_client.run`` sends and answers
it with a scripted success; the tests assert on that command's wire
fields.  The full-run tests drive a real ``ChatSorcarAgent.run``
against a scripted local model endpoint whose first answer is the
``run_agent`` tool call.  The module lives in this
directory for the same reason as ``test_agent_dispatch.py``: the tool
scans the third-party channel directory to tell channel names from paths.
"""

from __future__ import annotations

import contextlib
import gc
import uuid
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar import agent_dispatch, cron_agent, daemon_client
from kiss.agents.sorcar.agent_dispatch import RunOptions, dispatch_result, make_run_agent_tool
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.cron_agent import UNATTENDED_CHILD_PREAMBLE, unattended_child_suffix
from kiss.agents.sorcar.sea_apply import CHANNEL_PREAMBLE, apply_sea
from kiss.core.kiss_error import BudgetExceededError
from kiss.core.models import model_info
from kiss.tests.agents.sorcar.docker_test_containers import is_docker_available
from kiss.tests.agents.third_party_agents.recording_daemon import (
    RecordingDaemon,
    serve_recording_daemon,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
    request_text,
    tool_call_response,
)

PARENT_MODEL = "gpt-4o-mini"
PARENT_CONFIG = {"base_url": "http://127.0.0.1:1/v1", "api_key": "kiss-test-key"}
PARENT_BASE_PROMPT = "You are the parent run's replacement system prompt."
PARENT_SUFFIX = "Parent rule: answer in French."
PARENT_PROMPT_SUFFIX = "\n\nWhen done, append the word PARENT-SUFFIX to your summary."


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IsolatedKissHome]:
    """Isolated KISS_HOME / history DB / scratch repo with no reachable daemon."""
    isolated = IsolatedKissHome("kiss-run-agent-inherit-")
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(tmp_path / "no-daemon.json"))
    monkeypatch.delenv("KISS_CHANNEL_WORKSPACE", raising=False)
    try:
        yield isolated
    finally:
        isolated.cleanup()


@pytest.fixture()
def daemon() -> Iterator[RecordingDaemon]:
    """A daemon stand-in every dispatch reaches; each ``run`` costs 0.25 on chat ``chat-child``.

    The dispatcher hands ``cron_agent._daemon_endpoint_file`` to
    ``daemon_client.run`` as its explicit endpoint file, which takes
    precedence over the unreachable ``KISS_SORCAR_LOCAL`` of :func:`env`.
    """
    with serve_recording_daemon(
        cron_agent, "_daemon_endpoint_file", cost=0.25, tokens=10, steps=1, chat_id="chat-child"
    ) as stand_in:
        yield stand_in


def _sent(daemon: RecordingDaemon) -> dict[str, Any]:
    """Return the latest ``run`` command *daemon* received (a copy)."""
    return dict(daemon.run_commands[-1])


def _parent_after_a_run(repo: Path) -> ChatSorcarAgent:
    """A ``ChatSorcarAgent`` carrying the state a real ``run`` leaves behind.

    The values are the public per-run attributes ``run`` assigns (the
    full-run tests below check that assignment end to end); setting them
    directly keeps these tests independent of a model endpoint.
    """
    parent = ChatSorcarAgent("inherit-parent")
    # A parent whose task asks for sub-agents may dispatch children of
    # its own model family (fanout_guard.same_model_conflict).
    parent.task_description = "delegate the greeting to a sub-agent"
    parent.model_name = PARENT_MODEL
    parent._launch_model_name = PARENT_MODEL
    parent.model_config = dict(PARENT_CONFIG)
    parent.max_budget = 4.0
    parent.budget_used = 1.0
    parent._chat_id = "chat-parent"
    parent._base_system_prompt = PARENT_BASE_PROMPT
    parent._system_prompt_suffix = PARENT_SUFFIX
    parent._prompt_suffix = PARENT_PROMPT_SUFFIX
    parent._use_web_tools = False
    parent._use_memory_override = True
    parent.compaction = False
    parent.work_dir = str(repo)
    return parent


# SEA scripts whose ``settings()`` picks a model (label -> source).
PICKS_MODEL = {
    "settings": """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'model': 'claude-sonnet-4-5'}
""",
    "worker": """
from kiss.agents.seas.base.base_sea import WorkerSea

class Sea(WorkerSea):
    def settings(self, settings):
        return settings | {'model': 'claude-sonnet-4-5'}
""",
    # The SEA class defined under a condition the script evaluates
    # at import time (true on every platform the suite runs on).
    "conditional": """
import os
from kiss.agents.seas.base.base_sea import BaseSea

if os.name in ('posix', 'nt'):
    class Sea(BaseSea):
        def settings(self, settings):
            return settings | {'model': 'claude-sonnet-4-5'}
""",
}

# SEA scripts that leave the model (and so the parent's endpoint) alone.
LEAVES_INHERITANCE = {
    "none": """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'model': None}
""",
    # A SEA with no ``settings`` and a module-level ``model()``
    # (an ordinary function, not a method of the SEA).
    "legacy_getter": """
from kiss.agents.seas.base.base_sea import BaseSea

def model() -> str:
    return 'claude-sonnet-4-5'

class Sea(BaseSea):
    pass
""",
    "empty": """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {}
""",
}

# SEA scripts whose settings cannot be evaluated: (label, source, expected
# error prefix with ``{canonical!r}`` standing for the script's resolved path).
BROKEN = [
    ("unparsable", "def settings(:\n", "Error: SEA {canonical!r} failed to import"),
    (
        "no_class",
        "def settings():\n    return {'model': 'claude-sonnet-4-5'}\n",
        "Error: SEA {canonical!r} must define exactly one subclass "
        "of BaseSea (kiss.agents.seas.base.base_sea); found none",
    ),
    (
        "async",
        """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    async def settings(self, settings):  # a coroutine, not a dict
        return settings
""",
        "Error: settings() of SEA {canonical!r} must return a dict, got coroutine",
    ),
    (
        "raising",
        """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        raise RuntimeError('boom')
""",
        "Error: settings() of SEA {canonical!r} raised: RuntimeError: boom",
    ),
    (
        "unknown_key",
        """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'models': 'x'}
""",
        "Error: SEA {canonical!r}: settings()",
    ),
    (
        "wrong_type",
        """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'model': 5}
""",
        "Error: SEA {canonical!r}: settings()",
    ),
]


def _write_script(repo: Path, label: str, body: str) -> Path:
    """Write *body* as ``scripts/<label>_sea.py`` under *repo* and return its path."""
    scripts = repo / "scripts"
    scripts.mkdir(exist_ok=True)
    script = scripts / f"{label}_sea.py"
    script.write_text(body)
    return script


def _dispatch(
    parent: Any,
    inherit: bool = True,
    model_name: str = "",
    budget: float | None = None,
    options: RunOptions | None = None,
) -> daemon_client.TaskResult:
    """Run ``dispatch_result`` for ``sorcar_sea.py`` on *parent*'s repo."""
    result = dispatch_result(
        "sorcar_sea",
        "say hi",
        agent_dispatch.DEFAULT_AGENT_PATH,
        parent.work_dir,
        model_name,
        budget,
        30.0,
        parent_agent=parent,
        inherit=inherit,
        options=options or RunOptions(),
    )
    assert isinstance(result, daemon_client.TaskResult), result
    return result


class TestDispatchResultInheritance:
    """``dispatch_result(inherit=True)`` fills the empty arguments from the caller."""

    def test_empty_arguments_come_from_the_parent(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """Model, same-model config, budget share, chat, web, memory, compaction."""
        parent = _parent_after_a_run(env.repo)
        _dispatch(parent)
        (call,) = daemon.run_commands
        assert call["model"] == PARENT_MODEL
        assert call["modelConfig"] == PARENT_CONFIG
        # With the configuration goes the caller's record of whose endpoint it
        # names: here the run's (a gateway), not the model's own registry one.
        assert call["modelOwnsEndpoint"] is False
        # (4.0 - 1.0 used) / 2: half of the remaining budget.
        assert call["maxBudget"] == pytest.approx(1.5)
        assert call["chatId"] == "chat-parent"
        assert call["systemPrompt"] == PARENT_BASE_PROMPT
        assert call["appendToSystemPrompt"] == PARENT_SUFFIX
        assert call["appendToPrompt"] == PARENT_PROMPT_SUFFIX
        assert call["useWebTools"] is False
        assert call["useMemory"] is True
        assert call["compaction"] is False
        assert call["provenance"]["compaction"] == "inherited"
        assert call["dockerImage"] == ""
        # The caller's ``tools()`` tools are resolved on the
        # daemon (callables cannot travel the wire): the flag asks for them.
        assert call["inheritTools"] is True

    def test_script_prompt_getters_win_over_the_inherited_prompts(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """The daemon applies the SEA's methods over the wire fields the parent filled.

        ``prompt(task)`` shapes the prompt body and leaves the inherited
        prompt suffix as sent; ``system_prompt()`` is staged as the
        run's hook (applied to the inherited base prompt plus suffix
        once the run assembles them), the inherited wire fields
        themselves stay as sent.
        """
        script = env.repo / "prompts_sea.py"
        script.write_text(
            """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'script base\\n\\n' + system_prompt + '\\n\\nscript addition'

    def prompt(self, task):
        return task + ' script prompt suffix'
"""
        )
        parent = _parent_after_a_run(env.repo)
        result = dispatch_result(
            "prompts",
            "say hi",
            str(script),
            str(env.repo),
            "",
            None,
            30.0,
            parent_agent=parent,
            inherit=True,
        )
        assert isinstance(result, daemon_client.TaskResult), result
        (call,) = daemon.run_commands
        cmd = dict(call)
        assert cmd["prompt"] == "say hi"
        assert cmd["systemPrompt"] == PARENT_BASE_PROMPT
        assert cmd["appendToSystemPrompt"] == PARENT_SUFFIX
        assert cmd["appendToPrompt"] == PARENT_PROMPT_SUFFIX
        # The daemon applies the script to the command exactly as sent;
        # ``prompt()`` changed the task so ``prompt`` is reported, the
        # system-prompt hook is staged but never listed.
        assert apply_sea(cmd) == {"prompt"}
        assert cmd["systemPrompt"] == PARENT_BASE_PROMPT
        assert cmd["appendToSystemPrompt"] == PARENT_SUFFIX
        # The run assembles ``systemPrompt + appendToSystemPrompt`` and
        # applies the hook to that.
        assembled = cmd["systemPrompt"] + cmd["appendToSystemPrompt"]
        assert cmd["systemPromptHook"](assembled) == (
            f"script base\n\n{PARENT_BASE_PROMPT}{PARENT_SUFFIX}\n\nscript addition"
        )
        assert cmd["prompt"] == "say hi script prompt suffix"
        assert cmd["appendToPrompt"] == PARENT_PROMPT_SUFFIX

    def test_explicit_arguments_win(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """Every explicitly passed value is kept, nothing is overwritten."""
        parent = _parent_after_a_run(env.repo)
        options = RunOptions(
            chat_id="chat-explicit",
            model_config={"base_url": "http://x/v1"},
            system_prompt="explicit base",
            add_to_system_prompt="explicit suffix",
            add_to_prompt="explicit prompt suffix",
            use_web_tools=True,
            use_memory=False,
            compaction=True,
        )
        _dispatch(parent, model_name=PARENT_MODEL, budget=0.5, options=options)
        (call,) = daemon.run_commands
        assert call["model"] == PARENT_MODEL
        assert call["modelConfig"] == {"base_url": "http://x/v1"}
        # The caller's record speaks about its own configuration, not the call's.
        assert "modelOwnsEndpoint" not in call
        assert call["maxBudget"] == 0.5
        assert call["chatId"] == "chat-explicit"
        assert call["systemPrompt"] == "explicit base"
        assert call["appendToSystemPrompt"] == "explicit suffix"
        assert call["appendToPrompt"] == "explicit prompt suffix"
        assert call["useWebTools"] is True
        assert call["useMemory"] is False
        assert call["compaction"] is True
        assert call["provenance"]["compaction"] == "explicit"

    def test_a_different_model_drops_the_parent_model_config(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """The parent's endpoint and key belong to its model only."""
        parent = _parent_after_a_run(env.repo)
        _dispatch(parent, model_name="claude-sonnet-4-5")
        assert _sent(daemon)["model"] == "claude-sonnet-4-5"
        assert _sent(daemon)["modelConfig"] is None
        assert "modelOwnsEndpoint" not in _sent(daemon)

    @pytest.mark.parametrize("label, body", PICKS_MODEL.items(), ids=list(PICKS_MODEL))
    def test_a_script_that_picks_its_model_gets_no_parent_model_config(
        self, env: IsolatedKissHome, daemon: RecordingDaemon, label: str, body: str
    ) -> None:
        """The daemon applies the script's ``model`` setting without touching ``modelConfig``.

        The parent's endpoint must therefore not be inherited when the
        script chooses the model: ``run_agent`` resolves the script's
        ``settings()`` (its ``model`` key) and hands them to
        ``dispatch_result``, where a ``model`` in them blocks the
        ``model_config`` inheritance.
        """
        parent = _parent_after_a_run(env.repo)
        run_agent = make_run_agent_tool(str(env.repo), parent)
        script = _write_script(env.repo, label, body)
        text = run_agent(task="say hi", agent=str(script), timeout="30")
        assert yaml.safe_load(text)["success"] is True, text
        assert _sent(daemon)["modelConfig"] is None
        # The wire ``model`` is still the parent's; the daemon's
        # override replaces it with the script's choice.
        assert _sent(daemon)["model"] == PARENT_MODEL

    @pytest.mark.parametrize(
        "label, body", LEAVES_INHERITANCE.items(), ids=list(LEAVES_INHERITANCE)
    )
    def test_a_script_that_names_no_model_keeps_the_parent_model_config(
        self, env: IsolatedKissHome, daemon: RecordingDaemon, label: str, body: str
    ) -> None:
        """A script that names no model, or sets it to ``None``, leaves the inheritance.

        So does a script defining the removed ``model()`` getter, which
        is an ordinary function now.
        """
        parent = _parent_after_a_run(env.repo)
        run_agent = make_run_agent_tool(str(env.repo), parent)
        script = _write_script(env.repo, label, body)
        text = run_agent(task="say hi", agent=str(script), timeout="30")
        assert yaml.safe_load(text)["success"] is True, text
        assert _sent(daemon)["modelConfig"] == PARENT_CONFIG
        assert _sent(daemon)["model"] == PARENT_MODEL

    @pytest.mark.parametrize("label, body, expected", BROKEN, ids=[b[0] for b in BROKEN])
    def test_a_script_whose_settings_cannot_be_evaluated_dispatches_nothing(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
        label: str,
        body: str,
        expected: str,
    ) -> None:
        """A syntax error, no SEA class or a non-dict ``settings`` is a clean error.

        A file that does not even compile "failed to import"; one that
        runs but misdeclares its settings names the settings() problem.
        The diagnostic names the script by its canonical path
        (``resolve_sea_path``), which on macOS differs from the ``/var``
        spelling of ``tmp_path``, and quotes it with ``!r`` (doubled
        backslashes on Windows).
        """
        parent = _parent_after_a_run(env.repo)
        run_agent = make_run_agent_tool(str(env.repo), parent)
        script = _write_script(env.repo, label, body)
        dispatched = len(daemon.run_commands)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            text = run_agent(task="say hi", agent=str(script), timeout="30")
            gc.collect()
        # An ``async def settings`` coroutine is closed, not dropped for
        # the GC to complain about ("was never awaited").
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert text.startswith(expected.format(canonical=str(script.resolve()))), text
        assert len(daemon.run_commands) == dispatched

    def test_an_explicit_model_wins_over_the_script_and_the_settings_argument_decides(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """An explicit model wins over the script's; ``dispatch_result`` obeys ``settings``.

        When the explicit model is the parent's launch model the
        parent's endpoint still applies.
        """
        parent = _parent_after_a_run(env.repo)
        run_agent = make_run_agent_tool(str(env.repo), parent)
        script = _write_script(env.repo, "settings", PICKS_MODEL["settings"])
        text = run_agent(task="say hi", agent=str(script), model=PARENT_MODEL, timeout="30")
        assert yaml.safe_load(text)["success"] is True, text
        assert _sent(daemon)["model"] == PARENT_MODEL
        assert _sent(daemon)["modelConfig"] == PARENT_CONFIG
        assert _sent(daemon)["provenance"]["model"] == "explicit"
        assert _sent(daemon)["provenance"]["timeout"] == "explicit"
        # ``dispatch_result`` itself: the ``settings`` argument decides.
        _dispatch(parent)
        assert _sent(daemon)["modelConfig"] == PARENT_CONFIG
        result = dispatch_result(
            "sorcar_sea",
            "say hi",
            agent_dispatch.DEFAULT_AGENT_PATH,
            str(env.repo),
            "",
            None,
            30.0,
            parent_agent=parent,
            inherit=True,
            settings={"model": "x"},
        )
        assert isinstance(result, daemon_client.TaskResult), result
        assert _sent(daemon)["modelConfig"] is None
        assert _sent(daemon)["model"] == PARENT_MODEL

    def test_an_empty_parent_model_config_is_not_forwarded(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """``{}`` means "no configuration": the daemon default applies."""
        parent = _parent_after_a_run(env.repo)
        parent.model_config = {}
        _dispatch(parent)
        assert _sent(daemon)["modelConfig"] is None

    def test_a_parent_without_a_run_inherits_only_its_defaults(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """A never-run ``ChatSorcarAgent`` has no budget or chat yet."""
        parent = ChatSorcarAgent("fresh-parent")
        parent.work_dir = str(env.repo)
        _dispatch(parent)
        (call,) = daemon.run_commands
        assert call["model"] == ""  # daemon default
        assert call["modelConfig"] is None
        assert call["maxBudget"] is None  # daemon default
        assert call["chatId"] == ""
        assert call["systemPrompt"] == ""
        assert call["appendToSystemPrompt"] == ""
        assert call["useWebTools"] is True  # the agent's initial per-run value
        assert call["useMemory"] is None

    def test_inherit_false_keeps_the_old_defaults(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """Programmatic callers that pass values explicitly are unaffected."""
        parent = _parent_after_a_run(env.repo)
        _dispatch(parent, inherit=False)
        (call,) = daemon.run_commands
        assert call["model"] == ""
        assert call["modelConfig"] is None
        assert call["maxBudget"] is None
        assert call["chatId"] == ""
        assert call["systemPrompt"] == ""
        assert call["appendToSystemPrompt"] == ""
        assert call["appendToPrompt"] == ""
        assert call["useWebTools"] is None
        assert call["useMemory"] is None
        assert call["inheritTools"] is False

    def test_unattended_preamble_follows_the_inherited_prompt_suffix(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """A cron sub-task's no-questions rule is added after the inherited suffix.

        A caller that is itself an unattended sub-task already carries
        the preamble in its suffix; the child's suffix is then the
        caller's, not the preamble twice.
        """
        parent = _parent_after_a_run(env.repo)
        parent.task_description = "nightly chores" + unattended_child_suffix("")
        _dispatch(parent)
        assert _sent(daemon)["appendToPrompt"] == (
            PARENT_PROMPT_SUFFIX + "\n\n" + UNATTENDED_CHILD_PREAMBLE
        )
        parent._prompt_suffix = unattended_child_suffix("")
        _dispatch(parent)
        assert _sent(daemon)["appendToPrompt"] == unattended_child_suffix("")

    def test_exhausted_parent_budget_raises_like_run_parallel(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """Nothing left to split: the fan-out signal propagates, no dispatch happens."""
        parent = _parent_after_a_run(env.repo)
        parent.budget_used = 4.0
        with pytest.raises(BudgetExceededError):
            _dispatch(parent)
        assert daemon.run_commands == []

    def test_channel_mode_inherits_nothing(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """A channel sub-task acts on an external service: no chat, model, or budget.

        The channel module's path is dispatched with ``inherit=False``
        and the task text verbatim (no prompt preamble: the daemon adds
        the channel preamble and the module's ``system_prompt()``
        to the system prompt), in the shared ``channel_work`` scratch
        directory.  Worktree and auto-commit follow the persisted
        settings on the wire, not the parent's run, and the module's
        ``ChannelSea`` base pins both off on the daemon.
        """
        from kiss.agents.third_party_agents.slack import slack_sea

        parent = _parent_after_a_run(env.repo)
        run_agent = make_run_agent_tool(str(env.repo), parent)
        text = run_agent(task="list channels", agent="slack", timeout="30")
        assert yaml.safe_load(text)["success"] is True, text
        (call,) = daemon.run_commands
        assert call["prompt"] == "list channels"
        assert call["seaPath"] == slack_sea.__file__
        assert call["workDir"] == str(env.kiss_home / "channel_work")
        assert call["tabScopeWorkDir"] == str(env.repo)
        assert call["model"] == ""
        assert call["modelConfig"] is None
        assert call["maxBudget"] is None
        assert call["chatId"] == ""
        assert call["systemPrompt"] == ""
        assert call["appendToSystemPrompt"] == ""
        assert call["appendToPrompt"] == ""
        assert call["useWebTools"] is None
        assert call["useMemory"] is None
        assert call["dockerImage"] == ""
        assert call["inheritTools"] is False
        # The daemon applies the channel script to the command as sent.
        cmd = dict(call)
        apply_sea(cmd)
        assert cmd["appendToSystemPrompt"] == CHANNEL_PREAMBLE.format(name="slack")
        assert cmd["systemPromptHook"]("ASSEMBLED").endswith(
            "ASSEMBLED\n\n" + slack_sea.SlackAgent.channel_system_prompt,
        )


def _run_parent(
    env: IsolatedKissHome,
    server: StandInModelServer,
    **kwargs: Any,
) -> ChatSorcarAgent:
    """Run a ``ChatSorcarAgent`` whose scripted model calls ``run_agent`` once."""
    parent = ChatSorcarAgent("inherit-e2e-parent")
    # The task asks for a sub-agent, so the child may share the parent's
    # model family (fanout_guard.same_model_conflict).
    result = parent.run(
        prompt_template="delegate to a sorcar sub-agent",
        model_name=STANDIN_MODEL,
        model_config=server.model_config,
        work_dir=str(env.repo),
        max_budget=4.0,
        web_tools=False,
        use_memory=True,
        is_parallel=False,
        verbose=False,
        **kwargs,
    )
    assert yaml.safe_load(result)["success"] is True, result
    return parent


class _DelegatingModel:
    """Scripted model: first ``run_agent(sorcar_sea.py)``, then ``finish``.

    With ``in_worktree=True`` the parent calls ``create_worktree`` first,
    the way a real task does before its first edit.  Keeps the text of
    every request so a test can check what system prompt the parent
    itself ran with.
    """

    def __init__(self, *, in_worktree: bool = False) -> None:
        self.turns = 0
        self.requests: list[str] = []
        self.script = (["create_worktree"] if in_worktree else []) + ["run_agent"]

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        self.turns += 1
        self.requests.append(request_text(request))
        if self.turns > len(self.script):
            return finish_response("delegated")
        if self.script[self.turns - 1] == "create_worktree":
            return tool_call_response("create_worktree", {})
        return tool_call_response(
            "run_agent",
            {"task": "say hi", "agent": agent_dispatch.DEFAULT_AGENT_PATH, "timeout": "30"},
        )


class _SwitchingModel:
    """Scripted model: ``set_model``, then ``run_agent`` on each of *models*, then ``finish``."""

    def __init__(self, switch_to: str, models: list[str]) -> None:
        self.calls = [("set_model", {"model_name": switch_to})] + [
            ("run_agent", {
                "task": "say hi", "agent": agent_dispatch.DEFAULT_AGENT_PATH, "timeout": "30",
                "model": model,
            })
            for model in models
        ]

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        if not self.calls:
            return finish_response("delegated")
        return tool_call_response(*self.calls.pop(0))


class TestFullRunInheritance:
    """A real ``ChatSorcarAgent.run`` → ``run_agent`` → recorded ``run`` command."""

    def test_direct_run_passes_its_live_state_to_the_sub_task(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """Model, config, budget share, chat, web/memory/compaction, the run's work dir."""
        env.write_config(classify_tasks=False)
        server = StandInModelServer(_DelegatingModel())
        try:
            parent = _run_parent(env, server, compaction=False)
        finally:
            server.stop()
        (call,) = daemon.run_commands
        assert call["model"] == STANDIN_MODEL
        assert call["modelConfig"]["base_url"] == server.url
        assert call["modelConfig"]["api_key"] == server.model_config["api_key"]
        assert 0.0 < call["maxBudget"] <= 2.0  # half of what was left of 4.0
        assert call["chatId"] == parent._chat_id != ""
        # A run given no system prompt of its own forwards none: the
        # default SYSTEM.md the parent ran with is not an override.
        assert call["systemPrompt"] == ""
        assert call["appendToSystemPrompt"] == ""
        assert call["useWebTools"] is False
        assert call["useMemory"] is True
        # The run's ``compaction`` keyword is the live state the child inherits.
        assert call["compaction"] is False
        assert call["dockerImage"] == ""
        # ``run`` normalises its work_dir with ``Path.resolve()`` (macOS tmp
        # dirs are ``/var`` -> ``/private/var`` symlinks).
        assert call["workDir"] == str(env.repo.resolve())
        assert parent._wt is None
        # The sub-task's spend folded into the parent's accounting.
        assert parent.budget_used >= 0.25

    def test_run_system_prompts_reach_the_sub_task(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """A run's ``base_system_prompt`` and ``system_prompt`` suffix go to the sub-task.

        The same two values ``run_parallel`` forwards: the parent's own
        request carried both, and the ``run_agent`` dispatch sends them
        as the sub-task's ``system_prompt`` / ``append_to_system_prompt``.
        """
        env.write_config(classify_tasks=False)
        model = _DelegatingModel()
        server = StandInModelServer(model)
        try:
            parent = _run_parent(
                env,
                server,
                base_system_prompt=PARENT_BASE_PROMPT,
                system_prompt=PARENT_SUFFIX,
            )
        finally:
            server.stop()
        assert PARENT_BASE_PROMPT in model.requests[0]
        assert PARENT_SUFFIX in model.requests[0]
        assert parent._base_system_prompt == PARENT_BASE_PROMPT
        assert parent._system_prompt_suffix == PARENT_SUFFIX
        (call,) = daemon.run_commands
        assert call["systemPrompt"] == PARENT_BASE_PROMPT
        assert call["appendToSystemPrompt"] == PARENT_SUFFIX

    def test_run_prompt_suffix_reaches_the_sub_task(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """The ``appendToPrompt`` text a run was given becomes the sub-task's.

        The daemon appends the suffix to the prompt itself and hands
        it to ``run(prompt_suffix=...)`` for the record; the dispatch
        sends it as the sub-task's ``append_to_prompt``.
        """
        env.write_config(classify_tasks=False)
        server = StandInModelServer(_DelegatingModel())
        try:
            parent = _run_parent(env, server, prompt_suffix=PARENT_PROMPT_SUFFIX)
        finally:
            server.stop()
        assert parent._prompt_suffix == PARENT_PROMPT_SUFFIX
        assert _sent(daemon)["appendToPrompt"] == PARENT_PROMPT_SUFFIX

    def test_worktree_run_passes_its_worktree_and_its_directory(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
    ) -> None:
        """A parent that created a worktree hands the sub-task that worktree's directory."""
        env.write_config(classify_tasks=False)
        server = StandInModelServer(_DelegatingModel(in_worktree=True))
        try:
            parent = _run_parent(env, server)
        finally:
            server.stop()
        try:
            (call,) = daemon.run_commands
            assert parent._wt_work_dir is not None
            worktree_dir = Path(call["workDir"])
            assert worktree_dir == parent._wt_work_dir
            assert worktree_dir != env.repo.resolve() and worktree_dir != env.repo
            assert ".kiss-worktrees" in worktree_dir.parts
        finally:
            parent.discard()

    def test_model_config_follows_the_model_the_caller_switched_to(
        self,
        env: IsolatedKissHome,
        daemon: RecordingDaemon,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The caller's config belongs to the model it runs now, not to its launch model.

        ``set_model`` replaces the caller's ``model_config`` with the new
        model's routing, here a ``MY_MODELS.json`` model's own endpoint
        and key: a sub-task that names no model inherits the new model
        WITH them and with the caller's record that the endpoint is that
        model's own, and one that names the launch model gets none of them.
        """
        env.write_config(classify_tasks=False)
        monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", env.kiss_home / "MY_MODELS.json")
        server = StandInModelServer(_SwitchingModel("switched-model", ["", STANDIN_MODEL]))
        try:
            assert not model_info.save_custom_model("switched-model", server.url, "switched-key")
            _run_parent(env, server)
        finally:
            server.stop()
        inheriting, on_launch_model = daemon.run_commands
        assert inheriting["model"] == "switched-model"
        assert inheriting["modelConfig"] == {"base_url": server.url, "api_key": "switched-key"}
        assert inheriting["modelOwnsEndpoint"] is True
        assert on_launch_model["model"] == STANDIN_MODEL
        assert on_launch_model["modelConfig"] is None
        assert "modelOwnsEndpoint" not in on_launch_model


@pytest.mark.slow
@pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running")
def test_parent_container_is_attached_by_the_sub_task(
    env: IsolatedKissHome,
    daemon: RecordingDaemon,
) -> None:
    """A parent inside a Docker container sends the sub-task into the same container.

    An attached ``DockerManager`` works in the container's working
    directory — the parent's mounted tree — so the sub-task works in the
    parent's tree like a ``run_parallel`` child.
    """
    import docker.errors

    from kiss.agents.sorcar.docker_manager import ATTACH_PREFIX, DockerManager

    # ``closing`` releases the client's connection pool even when the
    # container fails to start.  The name is chosen first so the cleanup
    # finds a container that ``run`` created but did not return (a failed
    # start, a lost reply).
    name = f"kiss-inherit-{uuid.uuid4().hex}"
    with contextlib.closing(docker.from_env()) as client:
        try:
            container = client.containers.run(
                "python:3.11-slim", command="sleep infinity", detach=True, name=name
            )
            container_id = str(container.id)
            parent = _parent_after_a_run(env.repo)
            with DockerManager(ATTACH_PREFIX + container_id) as manager:
                parent.docker_manager = manager
                assert manager.container is not None
                _dispatch(parent)
                assert _sent(daemon)["dockerImage"] == ATTACH_PREFIX + container_id
            # Explicit ``docker_image`` is not a tool argument: the only way a
            # sub-task reaches a container is through its parent.
            parent.docker_manager = None
            _dispatch(parent)
            assert _sent(daemon)["dockerImage"] == ""
        finally:
            with contextlib.suppress(docker.errors.NotFound):
                client.containers.get(name).remove(force=True)
