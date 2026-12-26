# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``BaseSea`` (``base_sea.py``) is the root layer of every run.

A plain chat run, a ``/xxx`` SEA run and the daemon-launched side
channels (task update, merge resolver) go through the methods of
:class:`kiss.agents.seas.base.base_sea.BaseSea` first, so editing that
one file customizes every run.  A case that needs the file itself
edited runs in a child process
(:mod:`kiss.tests.server.base_sea_root_layer_child`), which rebinds the
methods on ITS ``BaseSea`` before anything runs (what a daemon restart
after editing the file does) and drives the real pipeline there: the
daemon's ``run`` command with the real agent on the stand-in model, the
launcher's :func:`apply_sea` / ``evaluate_sea``, the side channels.  It
prints what it observed and the test asserts on that, so the class of
this process, which every run of it goes through, is never changed.
The rules of the fold, which hold for any layer, are checked on SEA
files written to ``tmp_path``.
"""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.base.base_sea import (
    ALLOW,
    SUMMARY_DUE_NOTE,
    SUMMARY_EVERY_STEPS,
    BaseSea,
    LLMReply,
    Verdict,
    allow_with_note,
    refuse,
)
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.sea_apply import RUN_CONFIG_FIELD, SETTING_FIELDS, apply_sea, load_layers
from kiss.agents.sorcar.sea_commands import (
    SeaError,
    base_llm_response_hook,
    base_prompt,
    base_system_prompt,
    base_tool_call_hook,
    sea_layers,
    sea_name,
)
from kiss.core.processes import run_process_group
from kiss.tests.conftest import source_pinned_env
from kiss.tests.server.base_sea_root_layer_child import (
    HOUSE_RULE,
    SEA_WITH_RULE,
    PlainRunHarness,
    house_tool,
)
from kiss.tests.server.parallel_agent_harness import system_text, tool_names

SEA_WITH_HOUSE_RULE = f"""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return system_prompt + {HOUSE_RULE!r}
"""

SEA_REPLACING_THE_SYSTEM_PROMPT = """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return "ONLY THIS"
"""

SEA_WITH_AN_EMPTY_PROMPT = """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def prompt(self, task):
        return ""
"""

_CHILD_DEADLINE_SECONDS = 240
"""The deadline of a child process; its slowest case, the daemon run, takes 5 s on an idle host.

A child still running then is killed with its whole process group, the
shells its daemon run started included.
"""


def _base_methods() -> dict[str, Any]:
    """Return the functions the class ``BaseSea`` itself holds, by attribute name."""
    return {name: attr for name, attr in vars(BaseSea).items() if inspect.isfunction(attr)}


@pytest.fixture(autouse=True)
def stock_base_in_this_process() -> Iterator[None]:
    """Check after each test that the methods of this process's ``BaseSea`` are its own.

    The edits of the root layer are the child processes' alone: the test
    rebound none of the class's methods, and each of them is a function
    that the class's own module defined.
    """
    before = _base_methods()
    yield
    after = _base_methods()
    assert after == before
    assert {method.__module__ for method in after.values()} == {BaseSea.__module__}


def _edited_base_case(case: str, scratch: Path) -> Any:
    """Run *case* in a child process that edits its own ``BaseSea``; return what it observed.

    Args:
        case: A case name of :mod:`kiss.tests.server.base_sea_root_layer_child`.
        scratch: A directory of the test's own, the child's working directory.
    """
    child = run_process_group(
        [sys.executable, "-m", "kiss.tests.server.base_sea_root_layer_child", case],
        _CHILD_DEADLINE_SECONDS,
        env=source_pinned_env(),
        cwd=str(scratch),
    )
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout.splitlines()[-1])


def test_tool_call_hook_fold_stops_at_the_first_refusing_verdict() -> None:
    """``base_tool_call_hook`` returns the first refusing ``Verdict`` of the chain, else ``ALLOW``.

    Only a ``Verdict`` is accepted: the former ``None`` (allow) and
    string (refuse) spellings, ``"OK"`` included, are script errors.
    """

    class Allows(BaseSea):
        def tool_call_hook(self, name: str, args: dict[str, Any]) -> Verdict:
            return ALLOW

    class FormerAllows(BaseSea):
        def tool_call_hook(self, name: str, args: dict[str, Any]) -> Any:
            return "OK"

    class FormerAllowsNone(BaseSea):
        def tool_call_hook(self, name: str, args: dict[str, Any]) -> Any:
            return None

    class Refuses(BaseSea):
        def tool_call_hook(self, name: str, args: dict[str, Any]) -> Verdict:
            return refuse("ok") if name == "Bash" else ALLOW

    class Broken(BaseSea):
        def tool_call_hook(self, name: str, args: dict[str, Any]) -> Any:
            return 1

    assert base_tool_call_hook([Allows(), Refuses()], "Bash", {}) == refuse("ok")
    assert base_tool_call_hook([Refuses(), Allows()], "Read", {}) == ALLOW
    assert base_tool_call_hook([Refuses(), Allows()], "Read", {}).allowed
    for broken in (FormerAllows(), FormerAllowsNone(), Broken()):
        with pytest.raises(SeaError, match=r"tool_call_hook\(\) of SEA .* must return a Verdict"):
            base_tool_call_hook([Allows(), broken], "Bash", {})
    with pytest.raises(ValueError, match="non-blank"):
        refuse("  ")


def _roles(request: dict[str, Any]) -> list[str]:
    """Return the roles of the messages of a model *request*, in order."""
    return [str(message.get("role")) for message in request["messages"]]


def test_plain_run_goes_through_the_customized_base(tmp_path: Path) -> None:
    """The daemon of a process whose ``BaseSea`` is edited applies it to a run that names no SEA.

    The run is the one of :class:`BaseSeaRootLayerDaemonTest`, made by
    the child's own daemon: the base's layers show in the requests the
    model got and in the results of its two scripted calls.
    """
    requests = _edited_base_case("plain_daemon_run", tmp_path)
    assert system_text(requests[0]).count(HOUSE_RULE) == 1, system_text(requests[0])
    assert "house_tool" in tool_names(requests[0])
    # The base's ``tool_call_hook`` refused the first call, which never
    # ran, and allowed the second, whose output came back.
    refused, allowed = _tool_results(requests)
    assert "Blocked by base" in refused and "rm -rf e1-blocked\n" not in refused, refused
    assert "e1-allowed\n" in allowed and "Blocked by base" not in allowed, allowed
    # The base's ``llm_call_hook`` reversed the messages of the first
    # request: the task leads and the system prompt follows it.
    roles = _roles(requests[0])
    assert roles[0] == "user" and roles[-1] == "system", roles


class BaseSeaRootLayerDaemonTest(PlainRunHarness):
    """The daemon applies the stock ``BaseSea`` to a run that names no SEA.

    The run is the real agent on the stand-in model, which makes two
    scripted tool calls and finishes: the base's layers show in the
    requests the model got and in the results of its calls.
    """

    def test_plain_run_with_the_stock_base_passes_identity_hooks(self) -> None:
        requests = self.plain_run([
            ("Bash", {"command": "echo rm -rf e1-blocked", "description": "allowed"}),
            ("summary", {"description": "- did x"}),
        ])
        assert "house_tool" not in tool_names(requests[0])
        assert HOUSE_RULE not in system_text(requests[0])
        # The run's toolset holds ``summary``, so the stock base's cadence
        # rule is armed: no summary is due this early, so it lets both calls
        # (and the final ``finish``) through without a note.
        assert "summary" in tool_names(requests[0])
        ran, summarized = _tool_results(requests)
        assert "rm -rf e1-blocked\n" in ran, ran
        due = SUMMARY_DUE_NOTE.format(every=SUMMARY_EVERY_STEPS)
        assert due not in ran + summarized, (ran, summarized)
        assert "Blocked by base" not in ran + summarized, (ran, summarized)
        # The stock ``llm_call_hook`` leaves the order alone: system prompt first.
        assert _roles(requests[0])[0] == "system", _roles(requests[0])


def summary(description: str) -> str:
    """Stand in for the run's ``summary`` tool (the root layer reads only its name)."""
    return description


def _reply(step: int) -> LLMReply:
    return LLMReply("", [{"name": "Bash", "arguments": {"command": "ls"}}], step=step)


def test_stock_base_requires_a_summary_at_every_tenth_step() -> None:
    """At a 10th step every tool but ``summary`` and ``finish`` runs with the summary note.

    The step is the reply's (the footer's count).  ``finish`` is exempt
    at every step: a one-step run (or the agent's implicit-finish probe)
    must be able to end without a summary first.
    """
    sea = BaseSea()
    sea.tools([summary, house_tool])
    assert sea.has_summary_tool
    due = allow_with_note(SUMMARY_DUE_NOTE.format(every=SUMMARY_EVERY_STEPS))
    # Nothing ran yet: both the probe and a real finish pass.
    assert base_tool_call_hook([sea], "finish", {}) == ALLOW
    assert base_tool_call_hook([sea], "finish", {"success": True}) == ALLOW
    for step in range(1, 10):
        assert base_llm_response_hook([sea], _reply(step)) == ALLOW
        assert base_tool_call_hook([sea], "Bash", {"command": "ls"}) == ALLOW
    assert base_llm_response_hook([sea], _reply(10)) == ALLOW
    assert sea.step == 10 and sea.summary_due
    assert base_tool_call_hook([sea], "Bash", {"command": "ls"}) == due
    assert base_tool_call_hook([sea], "finish", {"success": True}) == ALLOW
    assert base_tool_call_hook([sea], "finish", {}) == ALLOW
    assert base_tool_call_hook([sea], "summary", {"description": "- ran ls"}) == ALLOW
    assert not sea.summary_due
    assert base_tool_call_hook([sea], "Bash", {"command": "ls"}) == ALLOW
    assert base_tool_call_hook([sea], "finish", {"success": True}) == ALLOW
    assert base_tool_call_hook([sea], "finish", {"success": True, "is_continue": True}) == ALLOW
    # A toolset without ``summary`` (tool_profile "none", a SEA that
    # drops it) is under no rule at all; ``tools`` restarts the count.
    sea.tools([house_tool])
    assert not sea.has_summary_tool and sea.step == 0
    for step in range(1, 11):
        base_llm_response_hook([sea], _reply(step))
    assert base_tool_call_hook([sea], "Bash", {"command": "ls"}) == ALLOW
    assert base_tool_call_hook([sea], "finish", {"success": True}) == ALLOW


def test_tool_call_hook_fold_keeps_the_notes_of_allowing_verdicts() -> None:
    """The chain's allowance carries every SEA's note, in order; a refusal still wins."""

    class Notes(BaseSea):
        def tool_call_hook(self, name: str, args: dict[str, Any]) -> Verdict:
            return allow_with_note(" note-a") if name == "Bash" else ALLOW

    class MoreNotes(BaseSea):
        def tool_call_hook(self, name: str, args: dict[str, Any]) -> Verdict:
            return allow_with_note(" note-b")

    class Refuses(BaseSea):
        def tool_call_hook(self, name: str, args: dict[str, Any]) -> Verdict:
            return refuse("no") if name == "Read" else ALLOW

    both = Verdict(True, " note-a note-b")
    assert base_tool_call_hook([Notes(), MoreNotes()], "Bash", {}) == both
    assert base_tool_call_hook([Notes(), MoreNotes()], "Edit", {}) == Verdict(True, " note-b")
    assert base_tool_call_hook([Notes(), Refuses()], "Read", {}) == refuse("no")
    assert base_tool_call_hook([Notes(), Refuses()], "Write", {}) == ALLOW
    with pytest.raises(ValueError, match="non-blank"):
        allow_with_note(" ")


def test_a_plain_command_runs_the_bare_base_and_names_no_sea() -> None:
    layers = load_layers({"prompt": "p"})
    assert [type(layer) for layer in layers] == [BaseSea]
    assert layers[0].path == Path(sea_commands.__file__).parents[1] / "seas/base/base_sea.py"
    assert sea_name(layers) == ""
    cmd: dict[str, Any] = {"prompt": "p", "useMemory": False}
    assert apply_sea(cmd) == set()
    record = cmd.pop(RUN_CONFIG_FIELD)
    # Every setting but the one the command carries is left to the daemon's defaults.
    assert record.pop("defaulted") == sorted(k for k in SETTING_FIELDS if k != "use_memory")
    assert record == {"sea": "", "channel": False, "pinned": {}}
    assert cmd["prompt"] == "p" and cmd["useMemory"] is False
    assert cmd["systemPromptHook"]("X") == "X"
    assert cmd["toolsHook"]([house_tool]) == [house_tool]
    assert cmd["llmCallHook"]([1]) == [1]
    assert cmd["toolCallHook"]("Bash", {}) == ALLOW
    # ``defines`` still asks what a SEA adds on top of the base.
    assert sea_commands.defines(layers, "system_prompt") is False


def test_customized_base_applies_to_a_plain_command(tmp_path: Path) -> None:
    plain = _edited_base_case("plain_command", tmp_path)
    assert plain["overridden"] == []
    assert plain["system_prompt"] == "X" + HOUSE_RULE
    assert plain["tools"] == ["house_tool"]  # the label of the base's own tool object
    assert plain["llm_call"] == [2, 1]
    assert Verdict(**plain["verdict"]) == refuse("Blocked by base")


def test_customized_base_runs_first_under_a_sea(tmp_path: Path) -> None:
    under = _edited_base_case("sea_on_the_base", tmp_path)
    assert under["overridden"] == ["prompt"]
    assert under["prompt"] == "[sea] do it"
    assert under["system_prompt"] == "X" + HOUSE_RULE + "\n\nSEA RULE"
    assert under["tools"] == ["house_tool"]
    assert under["sea"] == "rule"
    # ``/rule check`` reports the SEA's own methods, not the base's.
    assert under["defines_system_prompt"] is True
    assert under["defines_tools"] is False


def test_system_prompt_is_folded_like_prompt(tmp_path: Path) -> None:
    # Each layer's return is the next layer's input and the last return
    # is the run's prompt: no append/replace inference, no deduplication
    # (a sub-agent re-runs its own layers instead of inheriting the text).
    # The rule holds for any layer, so the lower one is a SEA file here.
    house = tmp_path / "house_sea.py"
    house.write_text(SEA_WITH_HOUSE_RULE)
    assert base_system_prompt(sea_layers(house), "X") == "X" + HOUSE_RULE
    assert base_system_prompt(sea_layers(house), "X" + HOUSE_RULE) == "X" + HOUSE_RULE + HOUSE_RULE
    sea = tmp_path / "rule_sea.py"
    sea.write_text(SEA_WITH_RULE)
    assert base_system_prompt(sea_layers(sea, house), "X") == "X" + HOUSE_RULE + "\n\nSEA RULE"
    replacing = tmp_path / "replace_sea.py"
    replacing.write_text(SEA_REPLACING_THE_SYSTEM_PROMPT)
    assert base_system_prompt(sea_layers(replacing, house), "X") == "ONLY THIS"
    assert base_system_prompt(sea_layers(replacing, house), "ONLY THIS") == "ONLY THIS"


def test_base_settings_pin_a_plain_run_unless_the_caller_chose_explicitly(tmp_path: Path) -> None:
    pinned = _edited_base_case("pinned_setting", tmp_path)
    persisted, explicit = pinned["persisted"], pinned["explicit"]
    assert persisted["overridden"] == ["useMemory"]
    assert persisted["useMemory"] is True
    assert persisted["pinned"] == {"use_memory": [False, True]}
    assert explicit["overridden"] == []
    assert explicit["useMemory"] is False


def test_base_prompt_rewrites_every_task_and_an_identity_passes_an_empty_one(
    tmp_path: Path,
) -> None:
    assert base_prompt([BaseSea()], "") == ""  # the stock base leaves an empty task alone
    # ``{task_id}`` is filled in whether or not a method changed the text:
    # the caller's own placeholder gets the id too (``""`` without one).
    assert base_prompt([BaseSea()], "about {task_id}", "T-1") == "about T-1"
    assert base_prompt([BaseSea()], "about {task_id}") == "about "
    rewritten = _edited_base_case("rewritten_prompt", tmp_path)
    assert rewritten["overridden"] == ["prompt"]
    assert rewritten["prompt"] == "p (be brief)"
    assert rewritten["evaluated"] == "t T-1 (be brief)"
    # A layer that turns a task into an empty one is refused, whichever layer it is.
    empty = tmp_path / "empty_sea.py"
    empty.write_text(SEA_WITH_AN_EMPTY_PROMPT)
    with pytest.raises(SeaError, match="must return a non-empty string"):
        base_prompt(sea_layers(empty), "t")


def _tool_results(requests: list[dict[str, Any]]) -> list[str]:
    """Return the ``tool`` message contents of the scripted model's last agentic request."""
    last = [request for request in requests if request.get("tools")][-1]
    return [str(m["content"]) for m in last["messages"] if m["role"] == "tool"]


def test_task_update_side_channel_goes_through_the_base(tmp_path: Path) -> None:
    # The task-update child (the /ask SEA asked about the parent) is
    # launched by the daemon itself, not through a ``run`` command; its
    # tool calls still pass the base's ``tool_call_hook``, whose refusal
    # reaches the model as the tool's result.
    update = _edited_base_case("task_update_side_channel", tmp_path)
    requests = update["requests"]
    assert update["text"] == "<p>report</p>"
    results = _tool_results(requests)
    assert len(results) == 1 and "Blocked by base" in results[0], results
    # The ask SEA's ``system_prompt`` replaces the whole prompt, so the
    # base's appended rule is (correctly) gone from this child.
    system = next(m for m in requests[0]["messages"] if m["role"] == "system")
    assert HOUSE_RULE not in str(system["content"])


def test_merge_resolver_side_channel_goes_through_the_base(tmp_path: Path) -> None:
    # The merge-conflict resolver (the /merge SEA) is launched by the
    # daemon after a conflicted auto-merge; it gets the base's tools and
    # hooks like every other run.
    requests = _edited_base_case("merge_side_channel", tmp_path)
    results = _tool_results(requests)
    assert len(results) == 2, results
    assert "Blocked by base" in results[0]
    assert results[1].startswith("echo")  # the base's tool ran (a step footer follows)
    names = {t["function"]["name"] for t in requests[0]["tools"]}
    assert "house_tool" in names
    # The merge SEA's ``system_prompt`` replaces the whole prompt, so the
    # base's appended rule is (correctly) gone from this child.
    system = next(m for m in requests[0]["messages"] if m["role"] == "system")
    assert HOUSE_RULE not in str(system["content"])
