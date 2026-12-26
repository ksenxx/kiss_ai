# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the SkillOpt agent (:mod:`kiss.agents.seas.skillopt.skillopt_sea`).

The optimizer's rollouts run in-process with :class:`SorcarAgent`, so the
whole loop is exercised against the scripted local model server: the
"model" runs the eval commands through the real Bash tool, the analysts
and ranker answer with scripted JSON, and the test checks the gate, the
state file, the candidate SEA and the proposal on disk.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from shlex import quote
from typing import Any

import psutil
import pytest

from kiss.agents.seas.sh import sh_sea
from kiss.agents.seas.skillopt import skillopt_sea
from kiss.agents.seas.skillopt.skillopt_sea import (
    ConstantTarget,
    Env,
    EvalTask,
    InProcessEnv,
    OptimizeConfig,
    Patch,
    Rollout,
    SeaTarget,
    SkillTarget,
    Target,
    apply_patch,
    edit_budget,
    format_report,
    load_evals,
    load_target,
    parse_patches,
    run_optimization,
    run_rollout,
    verify,
)
from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.agents.sorcar.sea_settings import WORKER_DEFAULTS, SeaError
from kiss.core import stop_signal, tool_interrupt
from kiss.core.context_compaction import COMPACTION_START_TOKENS, STUB_PREFIX
from kiss.core.llm_reply import LLMReply, zero_usage
from kiss.core.processes import pid_alive
from kiss.core.tool_verdict import ALLOW, end_run, refuse
from kiss.tests.agents.seas.sea_contract import assert_worker_contract, tool_names
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    ScriptedHandler,
    finish_body,
    serve,
    text_body,
    tool_call_body,
)
from kiss.tests.agents.sorcar.test_cost_audit_20261023 import (
    _llm_call,
    _model_costs,
    history_db,  # noqa: F401  (the fixture)
)
from kiss.tests.conftest import IS_WINDOWS, source_pinned_env, wait_for
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.parallel_agent_harness import (
    StandInModelServer,
    finish_response,
    tool_call_response,
)

_SH_SEA = Path(sh_sea.__file__).resolve()
_SKILLOPT_SEA = Path(skillopt_sea.__file__).resolve()
_EVALS = _SH_SEA.parent / "evals" / "sh_sea_evals.json"


def _rollout(command: str, output: str) -> list[bytes]:
    """Script one ``/sh`` rollout: a Bash call, then finish with *output*."""
    return [
        tool_call_body("Bash", {"command": command, "description": "run"}, 500),
        finish_body(f"<pre>{output}</pre>", 600),
    ]


def _patches_body(*patches: dict[str, Any], prose: str = "") -> bytes:
    """Script an analyst/ranker reply carrying *patches* (optionally wrapped in prose)."""
    return text_body(prose + json.dumps({"patches": list(patches)}))


def _copy_sh_sea(tmp_path: Path) -> Path:
    dest = tmp_path / "sh_sea.py"
    shutil.copy(_SH_SEA, dest)
    return dest


def _assigned_span(source: str, name: str) -> tuple[int, int]:
    """Return the 1-based first and last line of the value assigned to *name* in *source*."""
    (value,) = [
        stmt.value
        for stmt in ast.parse(source).body
        if isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets)
    ]
    return value.lineno, value.end_lineno or value.lineno


def _evals(tmp_path: Path, tasks: list[dict[str, Any]], **extra: Any) -> Path:
    path = tmp_path / "evals.json"
    path.write_text(json.dumps({"tasks": tasks, **extra}), encoding="utf-8")
    return path


def _config(
    tmp_path: Path, target: Path, evals: Path, url: str, **overrides: Any
) -> OptimizeConfig:
    values: dict[str, Any] = {
        "target": target,
        "evals": evals,
        "out_dir": tmp_path / "out",
        "model": MODEL,
        "model_config": {"base_url": url, "api_key": "local"},
        "max_workers": 1,
        "max_steps": 5,
    }
    values.update(overrides)
    return OptimizeConfig(**values)


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------


def test_sea_target_reads_splices_and_validates_the_prompt_constant(tmp_path: Path) -> None:
    """The trainable text of ``sh_sea.py`` is SYSTEM_PROMPT; candidates keep every other line."""
    target = load_target(_copy_sh_sea(tmp_path))
    assert isinstance(target, SeaTarget)
    assert target.kind == "sea"
    assert target.text() == sh_sea.ShSea().system_prompt("")
    tricky = 'Line one with a """triple""" and a back\\slash.\nLine two ends with a quote "'
    assert target.validate(tricky) == ""
    candidate = target.materialize(tricky, tmp_path / "cand")
    assert candidate.path.name == "sh_candidate.py"
    assert candidate.text() == tricky
    # Everything but the prompt is untouched: the candidate is loaded like a
    # SEA, so its ``settings()`` (a ``WorkerSea``, Bash profile) reach the
    # rollout exactly as the daemon would apply them.
    kwargs = candidate.rollout_kwargs()
    assert kwargs["system_prompt_hook"]("DEFAULT PROMPT") == tricky
    assert kwargs["tool_profile"] == "bash"
    assert kwargs["web_tools"] is False
    assert kwargs["use_memory"] is False
    # The folds the SEA does not override are ``BaseSea``'s identities.
    assert kwargs["tools_hook"]([greet_stub]) == [greet_stub]
    assert kwargs["prompt"]("run it") == "run it"
    original = _SH_SEA.read_text(encoding="utf-8")
    original_lines = original.splitlines()
    candidate_lines = candidate.path.read_text(encoding="utf-8").splitlines()
    first, last = _assigned_span(original, "SYSTEM_PROMPT")
    assert candidate_lines[: first - 1] == original_lines[: first - 1]
    assert candidate_lines[-(len(original_lines) - last) :] == original_lines[last:]
    kept = tmp_path / "kept.txt"  # a link at the proposal's name: replaced, not written through
    kept.write_text("kept", encoding="utf-8")
    if not IS_WINDOWS:  # making a link takes a privilege there
        target.proposal_path().symlink_to(kept)
    proposal = target.write_proposal("single line prompt")
    assert proposal == target.path.with_name("sh_sea.py.proposed")
    assert "'single line prompt'" in proposal.read_text(encoding="utf-8")
    assert kept.read_text(encoding="utf-8") == "kept" and not proposal.is_symlink()
    adopted = tmp_path / "adopted" / "sh_sea.py"
    adopted.parent.mkdir()
    shutil.copy(proposal, adopted)
    assert SeaTarget(adopted).text() == "single line prompt"
    assert target.text() == sh_sea.ShSea().system_prompt("")


def test_sea_target_accepts_inline_literals_and_rejects_other_shapes(tmp_path: Path) -> None:
    """``return "..."`` works too; a computed prompt or a missing method is an error."""
    annotated = tmp_path / "annotated_sea.py"
    annotated.write_text(
        """
from kiss.agents.seas.base.base_sea import BaseSea

PROMPT: str = "typed"


class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return PROMPT
""", encoding="utf-8"
    )
    assert SeaTarget(annotated).text() == "typed"
    assert SeaTarget(annotated).materialize("t2", tmp_path / "t2").text() == "t2"
    inline = tmp_path / "inline_sea.py"
    inline.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return "inline prompt"
""", encoding="utf-8")
    target = SeaTarget(inline)
    assert target.text() == "inline prompt"
    assert target.validate("changed") == ""
    assert target.materialize("changed", tmp_path / "c").text() == "changed"

    computed = tmp_path / "computed_sea.py"
    computed.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return "a" + "b"
""", encoding="utf-8")
    with pytest.raises(ValueError, match="string literal"):
        SeaTarget(computed).text()
    unbound = tmp_path / "unbound_sea.py"
    unbound.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return MISSING
""", encoding="utf-8")
    with pytest.raises(ValueError, match="module-level assignment"):
        SeaTarget(unbound).text()
    no_return = tmp_path / "noreturn_sea.py"
    no_return.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        pass
""", encoding="utf-8")
    with pytest.raises(ValueError, match="return statement"):
        SeaTarget(no_return).text()
    without = tmp_path / "without_sea.py"
    without.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def tools(self, tools):
        return tools + []
""", encoding="utf-8")
    with pytest.raises(ValueError, match=r"no system_prompt\(\) method"):
        SeaTarget(without).text()
    empty = tmp_path / "empty_sea.py"
    empty.write_text("""
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return ""
""", encoding="utf-8")
    with pytest.raises(ValueError, match="returned nothing"):
        SeaTarget(empty).rollout_kwargs()
    with pytest.raises(ValueError, match="not found"):
        SeaTarget(tmp_path / "nope_sea.py")
    with pytest.raises(ValueError, match="unsupported target"):
        load_target(tmp_path / "x.txt")


def test_sea_target_maps_every_setting_and_getter(tmp_path: Path) -> None:
    """Every ``settings()`` key and method (tools, hooks, ...) reaches the rollout kwargs."""
    sea = tmp_path / "full_sea.py"
    sea.write_text(
        '''
from kiss.agents.seas.base.base_sea import ALLOW, BaseSea, end_run, refuse

PROMPT = 'p'


class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return PROMPT

    def prompt(self, task):
        return 'fixed prompt suffix'

    def settings(self, settings):
        return settings | {
            'tool_profile': 'none', 'model': 'm', 'model_config': {'k': 1},
            'docker_image': 'img', 'use_web_tools': True, 'compaction': False,
        }

    def llm_call_hook(self, new_messages):
        return new_messages + ['seen']

    def tool_call_hook(self, name, args):
        return refuse('refused') if name == 'Bash' else ALLOW

    def llm_response_hook(self, reply):
        return end_run('TERMINAL') if 'TERMINAL' in reply.text else ALLOW

    def tools(self, tools):
        return tools + [greet]


def greet(name: str) -> str:
    """Greet.

    Args:
        name: Who.

    Returns:
        Text.
    """
    return "hi " + name
''',
        encoding="utf-8",
    )
    kwargs = SeaTarget(sea).rollout_kwargs()
    assert kwargs["system_prompt_hook"]("DEFAULT PROMPT") == "p"
    assert kwargs["tool_profile"] == "none"
    assert kwargs["model_name"] == "m"
    assert kwargs["model_config"] == {"k": 1}
    # The ``none`` profile with ``tools()`` fixes the whole tool set: no basic tools.
    assert kwargs["append_basic_tools"] is False
    assert kwargs["docker_image"] == "img"
    assert kwargs["web_tools"] is True
    assert kwargs["compaction"] is False
    assert kwargs["llm_call_hook"](["m"]) == ["m", "seen"]
    assert kwargs["tool_call_hook"]("Bash", {}) == refuse("refused")
    assert kwargs["tool_call_hook"]("Read", {}) == ALLOW
    # The response hook reaches the rollout like the other two hooks.
    assert kwargs["llm_response_hook"](_reply("TERMINAL reached")) == end_run("TERMINAL")
    assert kwargs["llm_response_hook"](_reply("going on")) == ALLOW
    assert [t.__name__ for t in kwargs["tools_hook"]([greet_stub])] == ["greet_stub", "greet"]
    assert kwargs["prompt"]("any task") == "fixed prompt suffix"
    assert "add_to_prompt" not in kwargs and "tools" not in kwargs
    added_tools = tmp_path / "list_sea.py"
    added_tools.write_text(
        """
from kiss.agents.seas.base.base_sea import BaseSea

def helper():
    return 1


class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'q'

    def tools(self, tools):
        return tools + [helper]
""",
        encoding="utf-8",
    )
    added = SeaTarget(added_tools).rollout_kwargs()
    # ``tools()`` extends the basic toolset: no profile is forced
    # and the eval set's ``append_basic_tools`` default stands.
    assert [t.__name__ for t in added["tools_hook"]([])] == ["helper"]
    assert "append_basic_tools" not in added and "tool_profile" not in added
    # Removed legacy getters are ordinary module functions: they configure nothing.
    legacy = tmp_path / "legacy_sea.py"
    legacy.write_text(
        """
from kiss.agents.seas.base.base_sea import BaseSea

def helper():
    return 1


class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'q'


def tools():
    return [helper]


def model():
    return 'm'


def tool_profile():
    return 'shell'


def append_to_system_prompt():
    return 'suffix'
""",
        encoding="utf-8",
    )
    only = SeaTarget(legacy).rollout_kwargs()
    # The module-level getters are not SEA methods: no setting is mapped
    # and every fold but ``system_prompt`` is ``BaseSea``'s identity.
    assert sorted(only) == [
        "llm_call_hook", "llm_response_hook", "prompt", "system_prompt_hook",
        "tool_call_hook", "tools_hook",
    ]
    assert only["system_prompt_hook"]("x") == "q"
    assert only["tools_hook"]([greet_stub]) == [greet_stub] and only["prompt"]("t") == "t"
    assert only["llm_call_hook"]([1]) == [1] and only["tool_call_hook"]("Bash", {}) == ALLOW
    assert only["llm_response_hook"](_reply("TERMINAL")) == ALLOW


def greet_stub(name: str) -> str:
    """Stand-in built-in tool handed to a SEA's ``tools()``."""
    return name


def _reply(text: str) -> LLMReply:
    """A model reply of *text* alone, as the response hook receives one."""
    return LLMReply(text, [], zero_usage(), 1, 0.0, 0)


def test_sea_target_rejects_invalid_tool_getters(tmp_path: Path) -> None:
    """Same contract as the daemon: ``tools()`` returns a list of callables, never a path."""
    for name, body in (
        ("path", "        return '/some/tools.py'"),
        ("ints", "        return tools + [1]"),
    ):
        bad = tmp_path / f"bad_{name}_sea.py"
        bad.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Sea(BaseSea):\n"
            "    def system_prompt(self, system_prompt):\n        return 'q'\n\n"
            f"    def tools(self, tools):\n{body}\n",
            encoding="utf-8",
        )
        # The fold runs when the rollout asks for its tools, in the daemon's words.
        tools_hook = SeaTarget(bad).rollout_kwargs()["tools_hook"]
        with pytest.raises(SeaError, match=r"tools\(\) .*must return a list of tool callables"):
            tools_hook([])
    malformed = tmp_path / "malformed_sea.py"
    malformed.write_text(
        """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'q'

    def settings(self, settings):
        return settings | {'tool_profile': 7}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be str, got int"):
        SeaTarget(malformed).rollout_kwargs()


def test_sea_fingerprint_detects_code_changes_outside_the_prompt() -> None:
    """The confinement gate compares ASTs with the prompt blanked."""
    base = (
        """
from kiss.agents.seas.base.base_sea import BaseSea

X = 'a'


class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return X

    def settings(self, settings):
        return settings | {'use_worktree': False}
"""
    )
    same_code = base.replace("'a'", "'totally different prompt'")
    changed = base.replace("False", "True")
    find = skillopt_sea._prompt_constant
    assert skillopt_sea._fingerprint(base, find) == skillopt_sea._fingerprint(same_code, find)
    assert skillopt_sea._fingerprint(base, find) != skillopt_sea._fingerprint(changed, find)
    assert ast.literal_eval(skillopt_sea._string_literal('ends with "')) == 'ends with "'
    assert ast.literal_eval(skillopt_sea._string_literal('a\n"""\\\n')) == 'a\n"""\\\n'


_TEMPLATE_MODULE = '''\
"""A harness that formats its prompt inside a class."""

SYSTEM_PROMPT = """\\
Work in {workdir}.
Be careful.{test_context}
"""
LIMIT = 3


class Harness:
    def system_prompt(self):
        return SYSTEM_PROMPT.format(workdir="/app", test_context="")
'''


def test_constant_target_reads_splices_and_keeps_the_template_fields(tmp_path: Path) -> None:
    """A named constant is the text; candidates must keep its code and its format fields."""
    module = tmp_path / "harness_core.py"
    module.write_text(_TEMPLATE_MODULE, encoding="utf-8")
    target = load_target(module, "SYSTEM_PROMPT")
    assert isinstance(target, ConstantTarget) and target.kind == "constant"
    assert target.text() == "Work in {workdir}.\nBe careful.{test_context}\n"
    assert target.rollout_kwargs() == {"base_system_prompt": target.text()}
    new = "Work in {workdir}.{test_context}\nVerify with the real checker.\n"
    assert target.validate(new) == ""
    candidate = target.materialize(new, tmp_path / "cand")
    assert candidate.path.name == "harness_core_candidate.py"
    assert isinstance(candidate, ConstantTarget) and candidate.text() == new
    ns: dict[str, Any] = {}
    exec(compile(candidate.path.read_text(encoding="utf-8"), "c", "exec"), ns)  # noqa: S102
    assert ns["Harness"]().system_prompt() == "Work in /app.\nVerify with the real checker.\n"
    assert ns["LIMIT"] == 3
    assert "replacement fields" in target.validate("Work in {workdir}.\n")
    assert "replacement fields" in target.validate(new + " {extra}")
    assert "not a valid format template" in target.validate(new + " stray }")
    assert "not a valid format template" in target.validate(
        new.replace("{workdir}", "{workdir:bad}")
    )
    assert "not a valid format template" in target.validate(new.replace("{workdir}", "{workdir!x}"))
    assert target.validate('"""' + new) == ""
    assert "does not compile" in ConstantTarget(module, "LIMIT").validate("x")
    with pytest.raises(ValueError, match="no module-level assignment"):
        ConstantTarget(module, "MISSING").text()
    with pytest.raises(ValueError, match="identifier"):
        ConstantTarget(module, "not-a-name")
    assert target.proposal_path() == tmp_path / "harness_core.py.proposed"
    assert target.write_proposal(new).read_text(encoding="utf-8") == candidate.path.read_text(
        encoding="utf-8"
    )
    assert isinstance(load_target(module), SeaTarget)


def test_skill_target_uses_the_whole_file_as_text(tmp_path: Path) -> None:
    """A SKILL.md is its own text and is injected as an appended system prompt."""
    skill = tmp_path / "SKILL.md"
    original = "---\nname: demo\n---\n# Demo\nDo things.\n"
    skill.write_text(original, encoding="utf-8")
    target = load_target(skill)
    assert isinstance(target, SkillTarget)
    assert target.kind == "skill"
    assert target.text() == skill.read_text(encoding="utf-8")
    assert target.rollout_kwargs() == {"system_prompt": target.text()}
    assert target.validate("anything") == ""
    candidate = target.materialize("# New\n", tmp_path / "cand")
    assert candidate.path == tmp_path / "cand" / "SKILL.md"
    assert candidate.text() == "# New\n"
    assert target.write_proposal("# P\n").read_text(encoding="utf-8") == "# P\n"
    assert target.proposal_path() == tmp_path / "SKILL.md.proposed"
    # A ``.proposed`` that is a link (to the skill itself) is replaced, never written through
    # (on Windows making a link takes a privilege, so there it is a plain file).
    target.proposal_path().unlink()
    if not IS_WINDOWS:
        target.proposal_path().symlink_to(skill)
    target.write_proposal("# Q\n")
    assert skill.read_text(encoding="utf-8") == original
    assert not target.proposal_path().is_symlink()
    # The target is the file as the run read it: an edit since is not proposed over.
    skill.write_text("# Edited\n", encoding="utf-8")
    assert target.text() == original
    with pytest.raises(ValueError, match="changed during the run"):
        target.write_proposal("# R\n")
    assert target.proposal_path().read_text(encoding="utf-8") == "# Q\n"


# --------------------------------------------------------------------------
# Eval set, verification, patches
# --------------------------------------------------------------------------


def test_load_evals_normalizes_and_validates(tmp_path: Path) -> None:
    """String ``expect`` becomes a list, ids default, duplicates and bad splits are errors."""
    evals = load_evals(
        _evals(
            tmp_path,
            [
                {"prompt": "echo a", "expect": "a"},
                {"id": "b", "prompt": "echo b", "split": "select"},
            ],
            rollout={"max_steps": 3},
        )
    )
    tasks = evals.tasks
    assert [t.id for t in tasks] == ["task1", "b"]
    assert tasks[0].expect == ["a"] and tasks[1].split == "select"
    assert evals.rollout == {"max_steps": 3}
    assert evals.env is None and evals.train_rollouts == []
    bare = tmp_path / "bare.json"
    bare.write_text('[{"id": "x", "prompt": "p"}]', encoding="utf-8")
    assert load_evals(bare).tasks[0].id == "x" and load_evals(bare).rollout == {}
    with pytest.raises(ValueError, match="unique"):
        load_evals(_evals(tmp_path, [{"id": "a", "prompt": "p"}, {"id": "a", "prompt": "q"}]))
    with pytest.raises(ValueError, match="split"):
        load_evals(_evals(tmp_path, [{"id": "a", "prompt": "p", "split": "test"}]))
    with pytest.raises(ValueError, match="module:Class"):
        load_evals(_evals(tmp_path, [{"id": "a", "prompt": "p"}], env={"class": "nocolon"}))
    # A rollout works in <batch>/<id>, beside the batch's rollouts.json: no two in one directory.
    for ids in (
        ["one", "./one"],
        ["a/b", "a"],
        ["One", "one"],
        ["rollouts.json"],
        ["../x"],
        ["rollouts.json/../one"],  # mkdir makes ``rollouts.json`` on its way to ``one``
        ["/x"],
        ["."],
    ):
        with pytest.raises(ValueError, match="work directory"):
            load_evals(_evals(tmp_path, [{"id": i, "prompt": "p"} for i in ids]))
    with pytest.raises(ValueError, match="a: expect_regex does not compile"):
        load_evals(_evals(tmp_path, [{"id": "a", "prompt": "p", "expect_regex": "["}]))
    real = load_evals(_EVALS)
    assert len(real.tasks) == 10 and real.rollout["web_tools"] is False


def test_load_evals_imports_train_rollouts_and_env(tmp_path: Path) -> None:
    """``train_rollouts`` is read relative to the eval set; unknown task ids are an error."""
    rollouts = [
        {
            "task_id": "a",
            "passed": False,
            "verdict": "wrong",
            "result": "r",
            "success": True,
            "trajectory": [{"role": "user", "text": "p"}],
            "cost": 0.1,
            "tokens": 5,
            "steps": 2,
        }
    ]
    (tmp_path / "rollouts.json").write_text(json.dumps(rollouts), encoding="utf-8")
    evals = load_evals(
        _evals(
            tmp_path,
            [
                {"id": "a", "prompt": "p", "split": "train"},
                {"id": "b", "prompt": "q", "split": "select"},
            ],
            train_rollouts="rollouts.json",
            env={
                "class": "kiss.agents.seas.skillopt.skillopt_sea:InProcessEnv",
                "defaults": {"max_steps": 2},
            },
        )
    )
    assert [r.task_id for r in evals.train_rollouts] == ["a"] and evals.train_rollouts[
        0
    ].error == ""
    env = skillopt_sea.make_env(evals.env, evals.rollout)
    assert isinstance(env, skillopt_sea.InProcessEnv) and env.defaults == {"max_steps": 2}
    assert isinstance(skillopt_sea.make_env(None, {"x": 1}), skillopt_sea.InProcessEnv)
    with pytest.raises(ValueError, match="not an Env"):
        skillopt_sea.make_env(
            {"class": "kiss.agents.seas.skillopt.skillopt_sea:EvalTask", "id": "a", "prompt": "p"},
            {},
        )
    with pytest.raises(ValueError, match="split 'train'"):
        load_evals(_evals(tmp_path, [{"id": "b", "prompt": "q"}], train_rollouts="rollouts.json"))
    with pytest.raises(ValueError, match="split 'train'"):
        load_evals(_evals(tmp_path, [{"id": "a", "prompt": "p"}], train_rollouts="rollouts.json"))


def test_verify_grades_expect_regex_check_and_success(tmp_path: Path) -> None:
    """Each verifier kind fails on its own condition; HTML is stripped first."""
    task = EvalTask(
        id="t", prompt="p", expect=["a &amp; b"], expect_regex=r"4\s*\n\s*5", check="test -f made"
    )
    assert verify(task, "<pre>a &amp;amp; b\n4\n5</pre>", True, tmp_path) == (
        False,
        "check exited 1: ",
    )
    (tmp_path / "made").touch()
    assert verify(task, "<pre>a &amp;amp; b\n4\n5</pre>", False, tmp_path) == (True, "pass")
    assert verify(task, "<pre>a &amp;amp; b 4 5</pre>", True, tmp_path)[1].startswith("regex")
    assert verify(task, "nothing", True, tmp_path) == (
        False,
        "missing expected text: ['a &amp; b']",
    )
    bare = EvalTask(id="t", prompt="p")
    assert verify(bare, "", True, tmp_path) == (True, "pass")
    assert verify(bare, "", False, tmp_path) == (False, "rollout did not finish successfully")
    # A run of "<" with no ">" after it is text, stripped in linear time (it was quadratic).
    started = time.thread_time()
    assert skillopt_sea.plain_text("<b>x</b>" + "<" * 200_000) == "x" + "<" * 200_000
    assert time.thread_time() - started < 5


def test_patches_parse_apply_and_budget() -> None:
    """Patch JSON is found inside prose, bad ops are dropped, anchors must exist."""
    reply = (
        'Sure. {"note": 1} then {"patches": [{"op": "add", "anchor": "", "text": "x"}, '
        '{"op": "nope"}, {"op": "delete", "anchor": "b"}]} trailing'
    )
    patches = parse_patches(reply)
    assert [(p.op, p.anchor, p.text) for p in patches] == [("add", "", "x"), ("delete", "b", "")]
    assert parse_patches("no json here") == []
    assert parse_patches('{"patches": "not a list"} {broken') == []
    text = "a b c"
    assert apply_patch(text, Patch("add", "", "\nd\n")) == "a b c\nd\n"
    assert apply_patch(text, Patch("add", "b", "+")) == "a b+ c"
    assert apply_patch(text, Patch("replace", "b", "B")) == "a B c"
    assert apply_patch(text, Patch("delete", " b", "")) == "a c"
    assert apply_patch(text, Patch("add", "zzz", "+")) is None
    assert apply_patch(text, Patch("replace", "zzz", "+")) is None
    assert skillopt_sea._clip("whole", 0) == "\n  [... 5 characters omitted ...]\n"
    assert [edit_budget(i, 5, 4, 2) for i in range(5)] == [4, 4, 3, 2, 2]
    assert edit_budget(0, 1, 4, 2) == 4
    assert edit_budget(3, 5, 2, 2) == 2


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------


def test_one_round_accepts_a_candidate_that_passes_more_selection_tasks(tmp_path: Path) -> None:
    """Rollouts run the real Bash tool; the gate accepts 1.0 > 0.5 and writes the proposal.

    Request order (max_workers=1): best on a, best on b, failure analyst
    (b failed), success analyst (a passed), ranker, candidate on a and b.
    """
    sea = _copy_sh_sea(tmp_path)
    evals = _evals(
        tmp_path,
        [
            {"id": "a", "prompt": "echo alpha", "expect": ["alpha"]},
            {
                "id": "b",
                "prompt": "echo beta",
                "expect": ["beta"],
                "check": "test -f marker",
                "setup": "touch marker",
            },
        ],
    )
    patch = {"op": "add", "anchor": "", "text": "Return the exact output.", "rationale": "r"}
    script = [
        *_rollout("echo alpha", "alpha"),
        *_rollout("echo beta", "wrong"),
        _patches_body(patch, prose="Analysis first.\n"),
        _patches_body(),
        _patches_body(patch, {"op": "replace", "anchor": "missing anchor", "text": "x"}),
        *_rollout("echo alpha", "alpha"),
        *_rollout("echo beta", "beta"),
    ]
    with serve(script) as (url, requests):
        report = run_optimization(_config(tmp_path, sea, evals, url))
    assert len(requests) == 11
    assert [tool_names(r) for r in requests if r.get("tools")] == [{"Bash", "finish"}] * 8
    bash_result = str(requests[1]["messages"][-1]["content"])
    assert "alpha" in bash_result
    analyst_prompt = str(requests[4]["messages"][-1]["content"])
    assert "FAILED" in analyst_prompt and "missing expected text: ['beta']" in analyst_prompt
    assert "echo beta" in analyst_prompt
    assert "PASSED" in str(requests[5]["messages"][-1]["content"])
    ranker_prompt = str(requests[6]["messages"][-1]["content"])
    assert "at most 4 patches" in ranker_prompt and "Return the exact output." in ranker_prompt
    assert "- b: 'echo beta' -> missing expected text: ['beta']" in ranker_prompt
    candidate_system = str(requests[7]["messages"][0]["content"])
    sh = sh_sea.ShSea()
    assert candidate_system.startswith(
        sh.system_prompt("").rstrip("\n") + "\nReturn the exact output."
    )
    assert "# Restricted tool profile: bash" in candidate_system

    assert report["improved"] is True
    assert report["best_score"] == 1.0 and report["rounds_done"] == 1
    round1 = report["rounds"][0]
    assert round1["best_score"] == 0.5 and round1["candidate_score"] == 1.0
    assert round1["accepted"] is True and round1["edit_budget"] == 4
    assert round1["best_results"] == {"a": True, "b": False}
    assert round1["candidate_results"] == {"a": True, "b": True}
    assert [p["op"] for p in round1["patches"]] == ["add", "replace"]
    assert report["total_cost"] > 0
    proposal = Path(report["proposal"])
    assert proposal == tmp_path / "sh_sea.py.proposed"
    assert SeaTarget(proposal.with_suffix("")).text() == sh.system_prompt("")
    ns: dict[str, Any] = {}
    exec(compile(proposal.read_text(encoding="utf-8"), str(proposal), "exec"), ns)  # noqa: S102
    proposed = ns["ShSea"]()
    assert (
        proposed.system_prompt("DEFAULT PROMPT")
        == sh.system_prompt("").rstrip("\n") + "\nReturn the exact output.\n"
    )
    # Every other line of the SEA is kept: its ``settings()`` still pin the Bash profile.
    assert proposed.settings({}) == sh.settings({}) == {
        "tool_profile": "bash", "locked": ["tool_profile"],
    }
    assert sea.read_text(encoding="utf-8") == _SH_SEA.read_text(encoding="utf-8")

    out = tmp_path / "out"
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["best_text"].endswith("Return the exact output.\n") and state["rounds_done"] == 1
    assert state["rejected"] == []
    rollouts = json.loads(
        (out / "round_01" / "train" / "rollouts.json").read_text(encoding="utf-8")
    )
    assert [r["passed"] for r in rollouts] == [True, False]
    trajectory = rollouts[1]["trajectory"]
    roles = [m["role"] for m in trajectory]
    assert roles[:2] == ["user", "assistant"] and roles[-1] == "result"
    assert "system" not in roles and roles.count("user") == 1
    calls = [m["text"] for m in trajectory if m["role"] == "assistant"]
    assert calls[0].startswith('[call Bash] {"command": "echo beta"')
    assert calls[1].startswith('[call finish] {"success": true')
    assert (out / "round_01" / "candidate" / "sh_candidate.py").exists()
    assert (out / "round_01" / "candidate.txt").read_text(encoding="utf-8") == state["best_text"]
    assert (out / "round_01" / "train" / "b" / "marker").exists()
    log = (out / "log.txt").read_text(encoding="utf-8")
    assert "skipped patch with missing anchor" in log and "accepted: 1.000 > 0.500" in log
    text = format_report(report)
    assert "proposal written to" in text and "+Return the exact output." in text
    assert skillopt_sea.status(str(out)) == text
    # ``fresh`` leaves a proposal that is not the file this run wrote: another run's, which
    # accepted the same text for the target since and published it as a run does.
    published = proposal.read_text(encoding="utf-8")
    SeaTarget(sea).write_proposal(state["best_text"])
    run_optimization(_config(tmp_path, sea, evals, "http://unused", max_cost=0.0, fresh=True))
    assert proposal.read_text(encoding="utf-8") == published
    assert not (out / "round_01").exists()


class MarkerEnv(Env):
    """A benchmark stand-in: a task passes when the text carries *marker* (or the task is ``easy``).

    Every call is appended to *log* as ``[work_root name, task ids]`` so the
    test can check which tasks were rolled out and which were imported.
    """

    def __init__(self, log: str, marker: str) -> None:
        self.log = Path(log)
        self.marker = marker

    def rollouts(
        self, target: Target, tasks: list[EvalTask], cfg: OptimizeConfig, work_root: Path
    ) -> list[Rollout]:
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps([work_root.name, [t.id for t in tasks]]) + "\n")
        text = target.text()
        rollouts = []
        for task in tasks:
            passed = self.marker in text or task.id == "easy"
            verdict = "pass" if passed else f"text lacks {self.marker!r}"
            rollouts.append(
                Rollout(
                    task.id,
                    passed,
                    verdict,
                    "r",
                    True,
                    [{"role": "result", "text": "r"}],
                    0.01,
                    10,
                    1,
                )
            )
        return rollouts


def test_imported_trajectories_and_a_custom_env_drive_a_constant_target(tmp_path: Path) -> None:
    """Imported trajectories are the training rollouts of every round; the env gates the candidates.

    Model calls (no rollout touches the model): failure analyst and success
    analyst over the imported trajectories, then the ranker, in both rounds.
    """
    module = tmp_path / "harness_core.py"
    module.write_text(_TEMPLATE_MODULE, encoding="utf-8")
    long_trajectory = [{"role": "assistant", "text": "[call Bash] " + "x" * 1500}] * 20
    rollouts = [
        {
            "task_id": "t1",
            "passed": False,
            "verdict": "tests failed",
            "result": "",
            "success": True,
            "trajectory": long_trajectory,
            "cost": 0.5,
            "tokens": 100,
            "steps": 20,
        },
        {
            "task_id": "t2",
            "passed": True,
            "verdict": "resolved",
            "result": "",
            "success": True,
            "trajectory": [{"role": "result", "text": "done"}],
            "cost": 0.2,
            "tokens": 50,
            "steps": 5,
        },
    ]
    (tmp_path / "rollouts.json").write_text(json.dumps(rollouts), encoding="utf-8")
    log = tmp_path / "env_calls.jsonl"
    evals = _evals(
        tmp_path,
        [
            {"id": "t1", "prompt": "fix the bug", "split": "train"},
            {"id": "t2", "prompt": "add a flag", "split": "train"},
            {"id": "easy", "prompt": "select 1", "split": "select"},
            {"id": "hard", "prompt": "select 2", "split": "select"},
        ],
        train_rollouts="rollouts.json",
        env={"class": f"{__name__}:MarkerEnv", "log": str(log), "marker": "Verify"},
    )
    patch1 = {
        "op": "add",
        "anchor": "Be careful.",
        "text": " Verify with the checker.",
        "rationale": "",
    }
    patch2 = {"op": "add", "anchor": "", "text": "Also keep notes.", "rationale": ""}
    script = [
        _patches_body(patch1),
        _patches_body(),
        _patches_body(patch1),
        _patches_body(patch2),
        _patches_body(),
        _patches_body(patch2),
    ]
    with serve(script) as (url, requests):
        report = run_optimization(
            _config(
                tmp_path,
                module,
                evals,
                url,
                constant="SYSTEM_PROMPT",
                epochs=2,
                trajectory_total_chars=1000,
            )
        )
    assert len(requests) == 6
    failure_prompt = str(requests[0]["messages"][-1]["content"])
    assert "## Task t1" in failure_prompt and "tests failed" in failure_prompt
    assert "characters omitted" in failure_prompt and len(failure_prompt) < 6000
    assert "## Task t2" in str(requests[1]["messages"][-1]["content"])
    assert "- hard: 'select 2' -> text lacks 'Verify'" in str(
        requests[2]["messages"][-1]["content"]
    )
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert calls == [
        ["select_best", ["easy", "hard"]],
        ["select_candidate", ["easy", "hard"]],
        ["select_best", ["easy", "hard"]],
        ["select_candidate", ["easy", "hard"]],
    ]
    # Round 2's failure analyst sees the imported failure with the accepted text.
    round2_failure = str(requests[3]["messages"][-1]["content"])
    assert "## Task t1" in round2_failure and "Verify with the checker." in round2_failure
    rounds = report["rounds"]
    assert rounds[0]["accepted"] is True and rounds[0]["best_score"] == 0.5
    assert rounds[0]["candidate_score"] == 1.0
    assert rounds[1]["accepted"] is False and rounds[1]["reason"] == "rejected: 1.000 <= 1.000"
    assert report["kind"] == "constant" and report["best_score"] == 1.0
    proposal = Path(report["proposal"])
    assert proposal == tmp_path / "harness_core.py.proposed"
    ns: dict[str, Any] = {}
    exec(compile(proposal.read_text(encoding="utf-8"), str(proposal), "exec"), ns)  # noqa: S102
    assert (
        ns["Harness"]().system_prompt() == "Work in /app.\nBe careful. Verify with the checker.\n"
    )
    assert module.read_text(encoding="utf-8") == _TEMPLATE_MODULE
    log_text = (tmp_path / "out" / "log.txt").read_text(encoding="utf-8")
    assert log_text.count("using 2 imported trajectories for the training batch") == 2
    assert "rolling out the current best on the training batch" not in log_text
    assert not (tmp_path / "out" / "round_01" / "train").exists()
    assert not (tmp_path / "out" / "round_02" / "train").exists()


def test_a_candidate_whose_proposal_is_not_written_is_not_the_best(tmp_path: Path) -> None:
    """The round that cannot publish its winner accepts nothing: the state the run saves,
    and a resume starts from, is the text the proposal carries, and the round is played again."""
    module = tmp_path / "harness_core.py"
    module.write_text(_TEMPLATE_MODULE, encoding="utf-8")
    env = {"class": f"{__name__}:MarkerEnv", "log": str(tmp_path / "env"), "marker": "Verify"}
    tasks = [
        {"id": "t1", "prompt": "p", "split": "train"},
        {"id": "t2", "prompt": "q", "split": "select"},
    ]
    evals = _evals(tmp_path, tasks, env=env)
    patch = {"op": "add", "anchor": "Be careful.", "text": " Verify.", "rationale": ""}
    (tmp_path / "harness_core.py.proposed").mkdir()  # where the proposal cannot be written
    with serve([_patches_body(patch)] * 2) as (url, requests):
        with pytest.raises(OSError):
            run_optimization(_config(tmp_path, module, evals, url, constant="SYSTEM_PROMPT"))
    assert len(requests) == 2  # the failure analyst and the ranker
    state = json.loads((tmp_path / "out" / "state.json").read_text(encoding="utf-8"))
    assert state["best_text"] == state["original_text"] and "proposal" not in state
    assert state["rounds_done"] == 0 and state["history"] == []
    assert "no candidate beat the original" in skillopt_sea.status(str(tmp_path / "out"))


def test_second_round_resumes_and_rejects_a_tie_or_regression(tmp_path: Path) -> None:
    """Resuming continues from the accepted text; a candidate scoring <= best is buffered."""
    sea = _copy_sh_sea(tmp_path)
    evals = _evals(
        tmp_path,
        [
            {"id": "a", "prompt": "echo alpha", "expect": ["alpha"], "split": "train"},
            {"id": "b", "prompt": "echo beta", "expect": ["beta"]},
            {"id": "c", "prompt": "echo gamma", "expect": ["gamma"], "split": "select"},
        ],
    )
    first = {"op": "add", "anchor": "", "text": "First rule.", "rationale": ""}
    # Round 1: train = a, b; select = b, c (c is rolled out separately for the best).
    script = [
        *_rollout("echo alpha", "alpha"),
        *_rollout("echo beta", "wrong"),
        *_rollout("echo gamma", "gamma"),
        _patches_body(first),
        _patches_body(),
        _patches_body(first),
        *_rollout("echo beta", "beta"),
        *_rollout("echo gamma", "gamma"),
    ]
    with serve(script) as (url, requests):
        report = run_optimization(_config(tmp_path, sea, evals, url))
    assert len(requests) == 13
    assert report["rounds"][0]["accepted"] is True
    assert report["rounds"][0]["best_results"] == {"b": False, "c": True}
    assert (tmp_path / "out" / "round_01" / "select_best" / "rollouts.json").exists()

    second = {"op": "replace", "anchor": "First rule.", "text": "Second rule.", "rationale": ""}
    # Round 2 (resumed): everything passes for the best; the candidate loses c -> rejected.
    script = [
        *_rollout("echo alpha", "alpha"),
        *_rollout("echo beta", "beta"),
        *_rollout("echo gamma", "gamma"),
        _patches_body(second),
        _patches_body(second),
        *_rollout("echo beta", "beta"),
        *_rollout("echo gamma", "nope"),
    ]
    with serve(script) as (url, requests):
        report = run_optimization(_config(tmp_path, sea, evals, url))
    assert len(requests) == 12
    assert report["rounds_done"] == 2 and len(report["rounds"]) == 2
    round2 = report["rounds"][1]
    assert round2["round"] == 2 and round2["accepted"] is False
    assert round2["best_score"] == 1.0 and round2["candidate_score"] == 0.5
    assert round2["reason"] == "rejected: 0.500 <= 1.000"
    assert "First rule." in str(requests[6]["messages"][-1]["content"])
    assert "Second rule." in str(requests[8]["messages"][0]["content"])
    state = json.loads((tmp_path / "out" / "state.json").read_text(encoding="utf-8"))
    assert state["best_text"].endswith("First rule.\n")
    assert [r["round"] for r in state["rejected"]] == [2]
    assert state["rejected"][0]["patches"][0]["text"] == "Second rule."
    assert "First rule." in (tmp_path / "sh_sea.py.proposed").read_text(encoding="utf-8")

    # Round 3: the ranker sees the rejected buffer; patches that change nothing end the round.
    script = [
        *_rollout("echo alpha", "alpha"),
        *_rollout("echo beta", "beta"),
        *_rollout("echo gamma", "gamma"),
        _patches_body(second),
        _patches_body({"op": "delete", "anchor": "absent", "text": ""}),
    ]
    with serve(script) as (url, requests):
        report = run_optimization(_config(tmp_path, sea, evals, url))
    assert len(requests) == 8
    assert "Second rule." in str(requests[7]["messages"][-1]["content"])
    assert report["rounds"][2]["reason"] == "ranked patches did not change the text"

    # Round 4: no patches at all ends the round before ranking; ``fresh`` restarts from scratch.
    script = [
        *_rollout("echo alpha", "alpha"),
        *_rollout("echo beta", "beta"),
        *_rollout("echo gamma", "gamma"),
        _patches_body(),
    ]
    with serve(script) as (url, requests):
        report = run_optimization(_config(tmp_path, sea, evals, url, fresh=True))
    assert len(requests) == 7
    assert report["rounds_done"] == 1 and report["improved"] is False
    assert report["rounds"][0]["reason"] == "analysts proposed no patches"
    assert "no candidate beat the original" in format_report(report)
    assert not (tmp_path / "sh_sea.py.proposed").exists()
    out = tmp_path / "out"
    assert json.loads((out / "round_01" / "proposed_patches.json").read_text()) == []
    assert sorted(p.name for p in out.iterdir()) == ["log.txt", "round_01", "state.json"]

    # Round 5: a different eval set in the same out_dir is another run, not a resume.
    other = tmp_path / "other.json"
    other.write_text(
        json.dumps({"tasks": [{"id": "z", "prompt": "echo zeta", "expect": ["zeta"]}]}),
        encoding="utf-8",
    )
    script = [*_rollout("echo zeta", "zeta"), _patches_body()]
    with serve(script) as (url, requests):
        report = run_optimization(_config(tmp_path, sea, other, url))
    assert len(requests) == 3 and report["rounds_done"] == 1
    assert "starting over" in (out / "log.txt").read_text(encoding="utf-8")


def _bogus_profile_sea(tmp_path: Path) -> Path:
    """Write a target with an unknown ``tool_profile``: its rollouts fail at once, free."""
    broken = tmp_path / "broken_sea.py"
    broken.write_text(
        """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'p'

    def settings(self, settings):
        return settings | {'tool_profile': 'bogus'}
""",
        encoding="utf-8",
    )
    return broken


def test_cost_cap_crashed_rollouts_and_epoch_batches(tmp_path: Path) -> None:
    """``max_cost`` stops before a round; a rollout exception is a failed task, not a crash."""
    sea = _copy_sh_sea(tmp_path)
    evals = _evals(tmp_path, [{"id": "a", "prompt": "echo alpha", "expect": ["alpha"]}])
    with serve([finish_body("<p>x</p>")]) as (url, requests):
        report = run_optimization(_config(tmp_path, sea, evals, url, max_cost=0.0))
    assert requests == [] and report["rounds_done"] == 0 and report["rounds"] == []
    assert "stopping: spent" in (tmp_path / "out" / "log.txt").read_text(encoding="utf-8")

    # An unknown tool_profile makes SorcarAgent.run raise: a failed rollout, not a crash.
    broken = _bogus_profile_sea(tmp_path)
    three = _evals(tmp_path, [{"id": t, "prompt": f"echo {t}", "expect": [t]} for t in "abc"])
    with serve([_patches_body()]) as (url, requests):
        report = run_optimization(
            _config(tmp_path, broken, three, url, out_dir=tmp_path / "out2", epochs=2, batch_size=2)
        )
    # Two epochs over three tasks in batches of two: [a, b], [c], [a, b], [c].
    assert report["rounds_done"] == 4
    assert [r["train_tasks"] for r in report["rounds"]] == [["a", "b"], ["c"], ["a", "b"], ["c"]]
    assert [r["edit_budget"] for r in report["rounds"]] == [4, 4, 3, 2]
    assert all(r["best_score"] == 0.0 for r in report["rounds"])
    rollouts = json.loads((tmp_path / "out2" / "round_02" / "train" / "rollouts.json").read_text())
    assert rollouts[0]["passed"] is False and "bogus" in rollouts[0]["error"]
    assert [len(r["messages"]) for r in requests] == [1] * 4
    # Resuming continues the epoch cycle where it stopped.
    with serve([_patches_body()]) as (url, requests):
        report = run_optimization(
            _config(tmp_path, broken, three, url, out_dir=tmp_path / "out2", epochs=1, batch_size=2)
        )
    assert [r["train_tasks"] for r in report["rounds"][4:]] == [["a", "b"], ["c"]]
    assert len(requests) == 2  # the analyst of each new round; no earlier round ran again


def test_run_rollout_applies_eval_defaults_and_prompt_settings(tmp_path: Path) -> None:
    """Eval-set ``rollout`` defaults reach ``SorcarAgent.run``; prompt settings shape the prompt."""
    fixed = tmp_path / "fixed_sea.py"
    fixed.write_text(
        """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'p'

    def prompt(self, task):
        return 'fixed prompt suffix'

    def settings(self, settings):
        return settings | {'tool_profile': 'bash'}
""",
        encoding="utf-8",
    )
    task = EvalTask(id="t", prompt="ignored task prompt", expect=["done"])
    with serve([finish_body("<p>done</p>")]) as (url, requests):
        cfg = _config(tmp_path, fixed, tmp_path / "unused.json", url)
        rollout = run_rollout(
            SeaTarget(fixed),
            task,
            cfg,
            tmp_path / "w1",
            {"append_basic_tools": False, "max_steps": 7},
        )
    assert rollout.passed and rollout.steps == 1
    assert tool_names(requests[0]) == {"finish"}
    user = [m for m in requests[0]["messages"] if m["role"] == "user"]
    assert "fixed prompt suffix" in str(user[0]["content"])
    assert "ignored task prompt" not in str(user[0]["content"])
    with serve(_rollout("echo hi", "hi")) as (url, requests):
        cfg = _config(tmp_path, fixed, tmp_path / "unused.json", url)
        rollout = run_rollout(SeaTarget(fixed), task, cfg, tmp_path / "w2", {"max_steps": 7})
    assert "Steps: 1/7" in str(requests[1]["messages"][-1]["content"])
    assert rollout.passed is False and rollout.verdict == "missing expected text: ['done']"


_BIG_OUTPUT_SEA = """
from kiss.agents.seas.base.base_sea import BaseSea


def big_output() -> str:
    '''Return a 20k-character tool output.'''
    return "line\\n" * 4000


class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'p'

    def settings(self, settings):
        return settings | {'tool_profile': 'none'%s}

    def tools(self, tools):
        return tools + [big_output]
"""


def _big_output_rollout(tmp_path: Path, name: str, extra_settings: str) -> list[str]:
    """Roll out a SEA of 31 big tool outputs; return the outputs the finish request carried."""
    sea = tmp_path / f"{name}_sea.py"
    sea.write_text(_BIG_OUTPUT_SEA % extra_settings, encoding="utf-8")
    task = EvalTask(id=name, prompt="Call big_output repeatedly.", expect=["done"])
    script = [tool_call_body("big_output", {}, 3000) for _ in range(30)]
    script.append(tool_call_body("big_output", {}, COMPACTION_START_TOKENS))
    script.append(finish_body("<p>done</p>", prompt_tokens=60_000))
    with serve(script) as (url, requests):
        cfg = _config(tmp_path, sea, tmp_path / "unused.json", url, max_steps=40)
        rollout = run_rollout(SeaTarget(sea), task, cfg, tmp_path / name)
    assert rollout.passed and rollout.steps == len(script), rollout
    sent = [m for m in requests[-1]["messages"] if m.get("role") == "tool"]
    assert len(sent) == 31
    return [str(m["content"]) for m in sent]


def test_run_rollout_honours_the_sea_compaction_setting(tmp_path: Path) -> None:
    """A target's ``compaction: False`` reaches the rollout's agent; without it the run compacts."""
    whole = _big_output_rollout(tmp_path, "off", ", 'compaction': False")
    # A stub keeps only the first 200 characters of the 20k-character output.
    assert all("line\n" * 4000 in text for text in whole)
    compacted = _big_output_rollout(tmp_path, "on", "")
    assert compacted[0].startswith(STUB_PREFIX)
    assert not compacted[-1].startswith(STUB_PREFIX)


def test_run_rollout_sub_task_inherits_the_prompt_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``run_agent`` sub-task of a rollout gets the eval set's ``prompt_suffix``.

    ``run_rollout`` appends the defaults' ``prompt_suffix`` to the prompt
    (after the SEA's ``prompt(task)`` shaped it) and hands it to
    ``SorcarAgent.run(prompt_suffix=...)``, so the dispatch inherits it
    like a daemon-run task's ``appendToPrompt``; the SEA's own suffix
    belongs to the prompt body and is not inherited.  A real local daemon
    runs the child; both agents call the same JSON/SSE model endpoint.
    """
    sea = tmp_path / "suffix_sea.py"
    sea.write_text(
        """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'p'

    def prompt(self, task):
        return task + '\\n\\nROLLOUT-SUFFIX'
""",
        encoding="utf-8",
    )
    requests: list[dict[str, Any]] = []

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        requests.append(request)
        if len(requests) == 1:
            return tool_call_response(
                "run_agent", {"task": "child task", "agent": "", "timeout": "30"}
            )
        return finish_response("<p>child ok</p>" if len(requests) == 2 else "<p>done</p>")

    # The task explicitly authorizes a sub-agent (the fanout guard otherwise refuses it).
    task = EvalTask(id="t", prompt="parent task: delegate to a sub-agent", expect=["done"])
    monkeypatch.setenv("KISS_DISABLE_TASK_CLASSIFIER", "1")
    home = tmp_path / "home"
    home.mkdir()
    model = StandInModelServer(respond)
    try:
        daemon = start_remote_daemon(
            tmp_path / "daemon", scheduler=False, config={"classify_tasks": False},
            env={"HOME": str(home), "USERPROFILE": str(home),
                 "PYTHONPATH": source_pinned_env()["PYTHONPATH"]},
        )
        try:
            monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.home / "sorcar-local.json"))
            cfg = _config(tmp_path, sea, tmp_path / "unused.json", model.url)
            rollout = run_rollout(
                SeaTarget(sea), task, cfg, tmp_path / "w1",
                {"max_steps": 7, "prompt_suffix": "\n\nEVAL-SUFFIX"},
            )
        finally:
            daemon.stop()
    finally:
        model.stop()
    assert rollout.passed, rollout
    assert len(requests) == 3, requests
    user = [m for m in requests[0]["messages"] if m["role"] == "user"]
    assert str(user[0]["content"]).rstrip().endswith("ROLLOUT-SUFFIX\n\nEVAL-SUFFIX")
    child = [m for m in requests[1]["messages"] if m["role"] == "user"]
    child_prompt = str(child[0]["content"])
    assert "child task" in child_prompt and child_prompt.count("EVAL-SUFFIX") == 1
    assert "ROLLOUT-SUFFIX" not in child_prompt
    assert "child ok" in str(requests[2]["messages"][-1]["content"])


def test_missing_split_is_an_error(tmp_path: Path) -> None:
    """An eval set with no train task (or no selection task) cannot be optimized."""
    sea = _copy_sh_sea(tmp_path)
    for only_split in ("select", "train"):
        evals = _evals(tmp_path, [{"id": "a", "prompt": "p", "split": only_split}])
        with pytest.raises(ValueError, match="at least one train task"):
            run_optimization(_config(tmp_path, sea, evals, "http://127.0.0.1:9/v1"))


# --------------------------------------------------------------------------
# SEA surface and CLI
# --------------------------------------------------------------------------


def test_sea_getters_and_tools_follow_the_contract(tmp_path: Path) -> None:
    """The SkillOpt SEA is registered as ``/skillopt`` and exposes optimize/status."""
    skillopt = skillopt_sea.SkilloptSea()
    assert skillopt.system_prompt("DEFAULT PROMPT").startswith("You are SkillOpt")
    assert [t.__name__ for t in skillopt.tools([])] == ["optimize", "status"]
    assert skillopt.tools([greet_stub])[0] is greet_stub
    declared = {"tool_profile": "shell"}
    assert_worker_contract(skillopt_sea, skillopt, declared)
    assert skillopt.system_prompt("") == skillopt_sea.SYSTEM_PROMPT
    # The artifacts default to the scratch dir, in the agents' temp directory, not to ``tmp/``.
    assert ("artifact dir (default: <scratch dir>/skillopt/<target stem>, in the Scratch dir "
            "of Task Settings)") in " ".join(skillopt_sea.SYSTEM_PROMPT.split())
    assert sea_commands.sea_settings(_SKILLOPT_SEA) == WORKER_DEFAULTS | declared
    cmd: dict[str, Any] = {"seaPath": str(_SKILLOPT_SEA), "prompt": "x.py evals.json"}
    # The hooks are written on every run, so the set lists the settings only.
    assert apply_sea(cmd) == {
        "toolProfile", "classifyTasks", "useWebTools", "useMemory",
    }
    assert cmd["classifyTasks"] is False and cmd["useWebTools"] is False
    assert cmd["useMemory"] is False
    assert "autoCommit" not in cmd and "useWorktree" not in cmd
    assert cmd["toolProfile"] == "shell" and cmd["prompt"] == "x.py evals.json"
    assert "appendBasicTools" not in cmd and "systemPrompt" not in cmd and "tools" not in cmd
    assert cmd["systemPromptHook"]("DEFAULT PROMPT") == skillopt_sea.SYSTEM_PROMPT
    assert [t.__name__ for t in cmd["toolsHook"]([greet_stub])] == [
        "greet_stub", "optimize", "status",
    ]
    # The SEA overrides neither call hook: the staged ones are identities.
    assert cmd["llmCallHook"]([{"role": "user", "content": "x"}]) == [
        {"role": "user", "content": "x"}
    ]
    assert cmd["toolCallHook"]("Bash", {"command": "ls"}) == ALLOW
    assert cmd["_runConfig"]["sea"] == "skillopt" and cmd["_runConfig"]["channel"] is False
    assert skillopt_sea.status(str(tmp_path / "none")) == f"no state.json under {tmp_path / 'none'}"
    # The tool wrapper with a zero cost cap runs no round and needs no model.
    sea = _copy_sh_sea(tmp_path)
    evals = _evals(tmp_path, [{"id": "a", "prompt": "echo a", "expect": ["a"]}])
    text = skillopt_sea.optimize(str(sea), str(evals), max_cost=0.0, model="unused-model")
    assert "rounds done: 0" in text
    assert (tmp_path / ".skillopt" / "sh_sea" / "state.json").exists()
    text = skillopt_sea.optimize(str(sea), str(evals), out_dir=str(tmp_path / "o"), max_cost=0.0)
    assert "rounds done: 0" in text and (tmp_path / "o" / "state.json").exists()


def test_cli_runs_the_optimizer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``python -m kiss.agents.seas.skillopt.skillopt_sea`` drives the loop from the terminal."""
    sea = _copy_sh_sea(tmp_path)
    evals = _evals(tmp_path, [{"id": "a", "prompt": "echo alpha", "expect": ["alpha"]}])
    script = [*_rollout("echo alpha", "alpha"), _patches_body()]
    with serve(script) as (url, requests):
        code = skillopt_sea.main(
            [
                "--target",
                str(sea),
                "--evals",
                str(evals),
                "--out-dir",
                str(tmp_path / "cli"),
                "--model",
                MODEL,
                "--model-config",
                json.dumps({"base_url": url, "api_key": "local"}),
                "--max-workers",
                "1",
                "--max-steps",
                "4",
                "--fresh",
            ]
        )
    assert code == 0 and len(requests) == 3
    out = capsys.readouterr().out
    assert "rounds done: 1" in out and "analysts proposed no patches" in out


def test_sea_target_rollout_composes_the_base_class_and_runs_prompt_only_on_the_real_task(
    tmp_path: Path,
) -> None:
    """A rollout evaluates the whole inheritance chain; ``prompt(task)`` sees no placeholder."""
    base = tmp_path / "base_sea.py"
    base.write_text(
        '''
from kiss.agents.seas.base.base_sea import BaseSea

def helper(x: str) -> str:
    """Help.

    Args:
        x: X.

    Returns:
        X.
    """
    return x


class Sea(BaseSea):
    def settings(self, settings):
        return settings | {'tool_profile': 'none'}

    def tools(self, tools):
        return tools + [helper]

    def system_prompt(self, system_prompt):
        return system_prompt + "\\n\\n" + 'BASE RULES'
''',
        encoding="utf-8",
    )
    target = tmp_path / "strict_sea.py"
    target.write_text(
        "import json\n\nfrom kiss.agents.sorcar.sea_commands import sea_class\n\n\n"
        "PROMPT = 'strict'\n\n\n"
        f"class Sea(sea_class({str(base)!r})):\n"
        "    def system_prompt(self, system_prompt):\n        return PROMPT\n\n"
        "    def prompt(self, task):\n        return json.loads(task)['text']\n",
        encoding="utf-8",
    )
    kwargs = SeaTarget(target).rollout_kwargs()
    # The trainable constant replaces the prompt; settings and tools are the base's.
    assert kwargs["system_prompt_hook"]("DEFAULT PROMPT") == "strict"
    assert kwargs["tool_profile"] == "none" and kwargs["append_basic_tools"] is False
    assert [t.__name__ for t in kwargs["tools_hook"]([])] == ["helper"]
    assert kwargs["prompt"]('{"text": "real task"}') == "real task"
    # A candidate copy in a scratch directory still finds the absolute base.
    assert SeaTarget(target).validate("tuned") == ""
    # A base next to the file is found from there, but not from a candidate
    # copy in a scratch directory: rejected at validation.
    relative = tmp_path / "relative_sea.py"
    relative.write_text(
        """
from pathlib import Path

from kiss.agents.sorcar.sea_commands import sea_class

PROMPT = 'rel'


class Sea(sea_class('base_sea.py', relative_to=Path(__file__).parent)):
    def system_prompt(self, system_prompt):
        return PROMPT
""",
        encoding="utf-8",
    )
    assert SeaTarget(relative).rollout_kwargs()["system_prompt_hook"]("x") == "rel"
    assert SeaTarget(relative).text() == "rel"
    assert "not an existing Python" in SeaTarget(relative).validate("tuned")
    # Every class of the chain contributes, base first, without ``super()``:
    # the base's text stays in the prompt.
    composed = tmp_path / "composed_sea.py"
    composed.write_text(
        f"from kiss.agents.sorcar.sea_commands import sea_class\n\n\n"
        f"class Sea(sea_class({str(base)!r})):\n"
        "    def system_prompt(self, system_prompt):\n"
        "        return system_prompt + '\\n\\nSTRICT'\n",
        encoding="utf-8",
    )
    composed_kwargs = SeaTarget(composed).rollout_kwargs()
    assert composed_kwargs["system_prompt_hook"]("DEFAULT") == "DEFAULT\n\nBASE RULES\n\nSTRICT"
    with pytest.raises(ValueError, match="string literal"):
        SeaTarget(composed).text()  # not a trainable constant


@pytest.mark.usefixtures("history_db")
def test_analyst_spend_is_charged_to_the_task_under_the_optimizer_model(tmp_path: Path) -> None:
    """An analyst call is a side call of the task: banked and filed under its model.

    It emits no ``llm_call``, so its spend must also be recorded under the
    row (as a ``decide`` call is), or the Spend panel files it under the
    task's own model.
    """
    fable = "claude-fable-5-1"
    task_id, _ = th._add_task("skillopt task", "", {"model": fable})
    th._queue_chat_event(_llm_call(fable, 1.0, 1_000), task_id)
    th._flush_chat_events()
    th._save_task_extra({"cost": 1.0, "tokens": 1_000, "steps": 1}, task_id=task_id)
    parent = ChatSorcarAgent("skillopt-spend-test")
    parent._last_task_id = task_id
    broken = _bogus_profile_sea(tmp_path)
    evals = _evals(tmp_path, [{"id": "a", "prompt": "echo a", "expect": ["a"]}])
    with serve([_patches_body()]) as (url, requests):
        run_optimization(_config(tmp_path, broken, evals, url, epochs=1, batch_size=1), parent)
    assert requests and parent.budget_used > 0  # the analyst calls, banked on the ledger
    steps = parent.total_steps
    th._save_task_extra(
        {
            "cost": 1.0 + parent.budget_used,
            "tokens": 1_000 + parent.total_tokens_used,
            "steps": 1,
            "endTs": 1,
        },
        task_id=task_id,
    )
    split = json.loads(_model_costs(task_id))
    assert split[fable] == [1.0, 1_000]
    assert split[MODEL][0] == pytest.approx(parent.budget_used)
    assert split[MODEL][1] == parent.total_tokens_used
    assert steps == 0  # not agent steps


# --------------------------------------------------------------------------
# Stop, failures inside a batch, and what a run owns in its out_dir
# --------------------------------------------------------------------------


def _gated_handler(held: int) -> Any:
    """Return a handler class that answers its *held*-th request only once ``gate`` is set."""

    class Gated(ScriptedHandler):
        calls: list[str] = []
        started = threading.Event()
        gate = threading.Event()

        def do_POST(self) -> None:  # noqa: N802
            self.calls.append(self.path)
            if len(self.calls) == held:
                self.started.set()
                self.gate.wait(60)
            super().do_POST()

    return Gated


def _wait_for(path: Path) -> None:
    """Wait until *path* exists, a minute at most."""
    assert wait_for(path.exists, timeout=60), f"{path} did not appear"


def _run_in_a_tool_call(stop: threading.Event, outcome: list[Any], fn: Any, *args: Any) -> None:
    """Call ``fn(*args)`` as a task's thread runs a tool: its Stop bound, inside a tool call."""
    stop_signal.set_thread_stop_event(stop)
    token = tool_interrupt.new_tool_call("optimize")
    tool_interrupt.register_tool_call(token)
    try:
        outcome.append(fn(*args))
    except BaseException as exc:  # noqa: BLE001 - the Stop, which the test asserts on
        outcome.append(exc)
    finally:
        tool_interrupt.unregister_tool_call(token)


@pytest.mark.parametrize("signal", ["task", "tool call"])
def test_a_stop_ends_the_batch_at_once_and_the_next_run_plays_the_round_again(
    tmp_path: Path, signal: str
) -> None:
    """A Stop of the task, or of the tool call, reaches the rollouts on their pool threads.

    Rollout a is done and the model call of rollout b in flight when the
    Stop comes: the run ends without waiting for the reply, rollout c and
    the analysts never start, and what a spent is saved.  The round is
    not history: the next run plays it again, in work directories of
    its own.
    """
    sea = _copy_sh_sea(tmp_path)
    evals = _evals(tmp_path, [{"id": t, "prompt": f"echo {t}", "expect": [t]} for t in "abc"])
    handler = _gated_handler(held=2)
    stop = threading.Event()
    outcome: list[Any] = []
    with serve([finish_body("<p>a</p>")], handler) as (url, _):
        cfg = _config(tmp_path, sea, evals, url)
        args = (stop, outcome, run_optimization, cfg)
        thread = threading.Thread(target=_run_in_a_tool_call, args=args)
        thread.start()
        try:
            assert handler.started.wait(60)
            if signal == "task":
                stop.set()
            else:
                assert tool_interrupt.interrupt_tool_call(thread.ident or 0)
            thread.join(20)
            ended = not thread.is_alive()
        finally:
            handler.gate.set()
            thread.join(120)
    assert ended and len(handler.calls) == 2
    expected = KeyboardInterrupt if signal == "task" else tool_interrupt.ToolCallInterrupted
    assert isinstance(outcome[0], expected)
    out = tmp_path / "out"
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["rounds_done"] == 0 and state["history"] == [] and state["total_cost"] > 0
    rollouts = json.loads((out / "round_01" / "train" / "rollouts.json").read_text())
    assert [(r["passed"], r["error"]) for r in rollouts] == [
        (True, ""),
        (False, "stopped"),
        (False, "stopped"),
    ]

    script = [finish_body(f"<p>{t}</p>") for t in "abc"] + [_patches_body()]
    with serve(script) as (url, _):
        report = run_optimization(_config(tmp_path, sea, evals, url))
    assert report["rounds_done"] == 1 and len(report["rounds"]) == 1
    assert report["rounds"][0]["best_score"] == 1.0
    assert report["total_cost"] > state["total_cost"]
    assert (out / "round_01_try2" / "train" / "rollouts.json").exists()


def test_a_stop_kills_the_setup_or_the_check_that_is_running(tmp_path: Path) -> None:
    """A task's command does not hold a stopped batch for as long as it likes to run.

    Each command publishes its process id and waits on its own release gate.  The Stop
    must kill that live process while its gate is still closed, not await a normal exit.
    """
    target = load_target(_copy_sh_sea(tmp_path))
    work = tmp_path / "work"
    # Under Git bash ``$$`` is the MSYS pid, which ``/proc/<pid>/winpid`` maps to the Windows one.
    own_pid = "$(cat /proc/$$/winpid)" if IS_WINDOWS else "$$"
    command = (
        f"echo {own_pid} > {{0}}.tmp && mv {{0}}.tmp {{0}}.pid && "
        "while [ ! -e {0}.release ]; do sleep 0.05; done"
    )
    slow = EvalTask(
        id="slow", prompt="p", setup=command.format("setup"), check=command.format("check")
    )
    outcome: list[Any] = []
    with serve([finish_body("<p>x</p>")]) as (url, requests):
        cfg = _config(tmp_path, target.path, tmp_path / "unused.json", url)
        calls = {
            "setup": (run_rollout, target, slow, cfg, work),
            "check": (verify, slow, "", True, work),
        }
        for name, call in calls.items():
            stop = threading.Event()
            thread = threading.Thread(target=_run_in_a_tool_call, args=(stop, outcome, *call))
            release = work / f"{name}.release"
            thread.start()
            try:
                _wait_for(work / f"{name}.pid")
                pid = int((work / f"{name}.pid").read_text())
                assert pid_alive(pid), f"the {name} exited before Stop"
                stop.set()
                thread.join(60)
                assert not thread.is_alive(), f"the Stop did not end the {name}"
                assert not release.exists() and not pid_alive(pid), name
            finally:
                stop.set()
                try:
                    release.touch()
                finally:
                    thread.join(60)
                    assert not thread.is_alive(), f"the {name} worker did not drain"
    assert outcome[0].error == "stopped" and outcome[0].cost == 0.0 and requests == []
    assert isinstance(outcome[1], subprocess.TimeoutExpired)
    assert outcome[1].cmd == slow.check


def test_a_stop_kills_a_regex_search_that_backtracks(tmp_path: Path) -> None:
    """An ``expect_regex`` that backtracks for minutes holds neither the Stop nor the process."""
    task = EvalTask(id="t", prompt="p", expect_regex="^(a+)+$")
    stop = threading.Event()
    outcome: list[Any] = []
    args = (stop, outcome, verify, task, "a" * 30 + "!", True, tmp_path)
    thread = threading.Thread(target=_run_in_a_tool_call, args=args, daemon=True)
    thread.start()
    try:
        child = _regex_child()
    finally:
        stop.set()
        thread.join(30)
    assert not thread.is_alive(), "the Stop did not end the regex search"
    assert isinstance(outcome[0], subprocess.TimeoutExpired), outcome
    assert "expect_regex '^(a+)+$'" in str(outcome[0])
    assert not child.is_running()


def _regex_child() -> psutil.Process:
    """Wait, a minute at most, for the child of this process that searches an ``expect_regex``."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        for child in psutil.Process().children():
            try:
                if skillopt_sea._REGEX_SEARCH in child.cmdline():
                    return child
            except psutil.Error:  # a child that ended meanwhile
                continue
        time.sleep(0.02)
    raise AssertionError("no regex search started")


@pytest.mark.parametrize("when", ["before the run", "while a setup runs"])
def test_a_stop_starts_no_setup_and_no_agent(tmp_path: Path, when: str) -> None:
    """After a Stop no setup starts, and no agent follows the setup that was running."""
    release = tmp_path / "release"
    setup = f"touch started; while [ ! -e {quote(str(release))} ]; do sleep 0.05; done"
    tasks = [{"id": t, "prompt": "p", "setup": setup} for t in ("one", "two")]
    stop = threading.Event()
    outcome: list[Any] = []
    with serve([finish_body("<p>x</p>")]) as (url, requests):
        cfg = _config(tmp_path, _copy_sh_sea(tmp_path), _evals(tmp_path, tasks), url)
        args = (stop, outcome, run_optimization, cfg)
        thread = threading.Thread(target=_run_in_a_tool_call, args=args)
        if when == "before the run":
            stop.set()
        thread.start()
        try:
            if when == "while a setup runs":
                _wait_for(tmp_path / "out" / "round_01" / "train" / "one" / "started")
            stop.set()
        finally:
            release.touch()
            thread.join(60)
    assert isinstance(outcome[0], KeyboardInterrupt) and requests == []
    started = sorted(path.parent.name for path in (tmp_path / "out").rglob("started"))
    assert started == ([] if when == "before the run" else ["one"])


_GATED_PROMPT_SEA = """
import os
import time

from kiss.agents.seas.base.base_sea import BaseSea

HERE = os.path.dirname(os.path.abspath(__file__))


def note(hook: str) -> None:
    with open(os.path.join(HERE, 'hooks.log'), 'a') as log:
        log.write(hook + '\\n')


class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        note('system_prompt')
        return 'p'

    def settings(self, settings):
        return settings | {'tool_profile': 'none'}

    def tools(self, tools):
        note('tools')
        return tools

    def prompt(self, prompt):
        note('prompt')
        open(os.path.join(HERE, 'prompt.held'), 'w').close()
        while not os.path.exists(os.path.join(HERE, 'gate')):
            time.sleep(0.02)
        return prompt
"""


def test_a_stop_starts_no_agent_after_the_prompt_hook_and_no_command(tmp_path: Path) -> None:
    """A Stop pressed while the target's ``prompt()`` runs is seen before the agent starts:
    none of its other hooks is called after it.  And no check is started after a Stop."""
    sea = tmp_path / "gated_sea.py"
    sea.write_text(_GATED_PROMPT_SEA, encoding="utf-8")
    check = EvalTask(id="b", prompt="p", check="touch checked")
    stop = threading.Event()
    outcome: list[Any] = []
    with serve([finish_body("<p>x</p>")]) as (url, requests):
        cfg = _config(tmp_path, sea, tmp_path / "unused.json", url)
        rollout = (run_rollout, load_target(sea), EvalTask(id="a", prompt="p"), cfg, tmp_path / "w")
        thread = threading.Thread(target=_run_in_a_tool_call, args=(stop, outcome, *rollout))
        thread.start()
        try:
            _wait_for(tmp_path / "prompt.held")
            stop.set()
        finally:
            (tmp_path / "gate").touch()
            thread.join(60)
        graded = (stop, outcome, verify, check, "", True, tmp_path)
        thread = threading.Thread(target=_run_in_a_tool_call, args=graded)
        thread.start()
        thread.join(60)
    assert outcome[0].error == "stopped" and requests == []
    assert (tmp_path / "hooks.log").read_text(encoding="utf-8").split()[-1] == "prompt"
    assert isinstance(outcome[1], subprocess.TimeoutExpired)
    assert not (tmp_path / "checked").exists()


class SleepingEnv(InProcessEnv):
    """An in-process env with a batch of its own, which knows nothing of a Stop: it sleeps."""

    def __init__(self, log: str) -> None:
        super().__init__()
        self.log = Path(log)

    def rollouts(
        self, target: Target, tasks: list[EvalTask], cfg: OptimizeConfig, work_root: Path
    ) -> list[Rollout]:
        self.log.write_text("started", encoding="utf-8")
        for _ in range(1200):
            time.sleep(0.05)
        return []


def test_a_stop_ends_the_batch_of_an_env_that_does_not_watch_for_it(tmp_path: Path) -> None:
    """The exception a Stop injects into the task's thread is not held back for such an env."""
    log = tmp_path / "env.log"
    env = {"class": f"{__name__}:SleepingEnv", "log": str(log)}
    evals = _evals(tmp_path, [{"id": "a", "prompt": "p"}], env=env)
    cfg = _config(tmp_path, _copy_sh_sea(tmp_path), evals, "http://unused")
    outcome: list[Any] = []
    args = (threading.Event(), outcome, run_optimization, cfg)
    thread = threading.Thread(target=_run_in_a_tool_call, args=args, daemon=True)
    thread.start()
    _wait_for(log)
    assert tool_interrupt.interrupt_tool_call(thread.ident or 0)
    thread.join(30)
    assert isinstance(outcome[0], tool_interrupt.ToolCallInterrupted)


_HOLDING_SEA = """
import os
import time

from kiss.agents.seas.base.base_sea import BaseSea


def hold(gate: str) -> str:
    '''Wait for the file *gate*, whatever Stop is pressed meanwhile.'''
    open(gate + '.held', 'w').close()
    while not os.path.exists(gate):
        time.sleep(0.05)
    return 'let go'


class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'p'

    def settings(self, settings):
        return settings | {'tool_profile': 'none'}

    def tools(self, tools):
        return tools + [hold]
"""


def test_a_stop_ends_the_batch_whose_rollout_does_not_end_with_it(tmp_path: Path) -> None:
    """A tool of the target that does not watch for a Stop holds its rollout, not the batch:
    after the grace the rollout is reported as stopped and the run ends, the tool still held.

    What the rollout's agent spent before the Stop is charged to the run.  The directory
    the rollout works in is still its own: a fresh run leaves it while the tool is held,
    and removes it once the rollout has ended, which asks nothing more of the model."""
    sea = tmp_path / "holding_sea.py"
    sea.write_text(_HOLDING_SEA, encoding="utf-8")
    gate = tmp_path / "gate"
    evals = _evals(tmp_path, [{"id": "a", "prompt": "Call hold."}])
    stop = threading.Event()
    outcome: list[Any] = []
    out = tmp_path / "out"
    script = [tool_call_body("hold", {"gate": str(gate)}, 500), finish_body("<p>x</p>")]
    with serve(script) as (url, requests):
        cfg = _config(tmp_path, sea, evals, url)
        fresh = _config(tmp_path, sea, evals, url, max_cost=0.0, fresh=True)
        args = (stop, outcome, run_optimization, cfg)
        thread = threading.Thread(target=_run_in_a_tool_call, args=args)
        thread.start()
        try:
            _wait_for(Path(f"{gate}.held"))
            stop.set()
            thread.join(skillopt_sea.STOP_GRACE_SECONDS + 30)
            ended = not thread.is_alive()
            state = json.loads((out / "state.json").read_text(encoding="utf-8"))
            rollouts = json.loads((out / "round_01" / "train" / "rollouts.json").read_text())
            run_optimization(fresh)
            kept = (out / "round_01" / "train" / "a").is_dir()
        finally:
            gate.touch()
            thread.join(60)
        deadline = time.monotonic() + 60
        while (out / "round_01").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
            run_optimization(fresh)
    assert ended and isinstance(outcome[0], KeyboardInterrupt)
    assert [(r["passed"], r["error"], r["tokens"]) for r in rollouts] == [(False, "stopped", 600)]
    assert state["total_cost"] == rollouts[0]["cost"] > 0
    assert kept and not (out / "round_01").exists() and len(requests) == 1
    assert json.loads((out / "state.json").read_text(encoding="utf-8"))["total_cost"] == 0.0


_STOPPED_CHILD = """
import sys
import threading
import time
from pathlib import Path

from kiss.agents.seas.skillopt.skillopt_sea import OptimizeConfig, run_optimization
from kiss.core import stop_signal


def press(stop, held):
    while not held.exists():
        time.sleep(0.02)
    stop.set()


tmp, url, model = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
stop = threading.Event()
stop_signal.set_thread_stop_event(stop)
threading.Thread(target=press, args=(stop, tmp / 'gate.held'), daemon=True).start()
cfg = OptimizeConfig(
    target=tmp / 'holding_sea.py', evals=tmp / 'evals.json', out_dir=tmp / 'out', model=model,
    model_config={'base_url': url, 'api_key': 'local'}, max_workers=1, max_steps=5,
)
try:
    run_optimization(cfg)
except KeyboardInterrupt:
    print('stopped')
"""


# A batch whose worker thread cannot be started (``RuntimeError: can't start new thread``)
# cancels the rollouts no worker took, so it leases ``<work_root>.live`` only for those
# running.  That failure is not driven here: it needs the process's thread limit exhausted
# while the test runs, which other processes of the same user make nondeterministic.
def test_a_rollout_left_running_does_not_keep_its_process_from_exiting(tmp_path: Path) -> None:
    """The process of a stopped run exits while the tool that ignored the Stop is still held.

    (A child that does not exit is killed at the timeout, which fails the test.)"""
    (tmp_path / "holding_sea.py").write_text(_HOLDING_SEA, encoding="utf-8")
    _evals(tmp_path, [{"id": "a", "prompt": "Call hold."}])
    gate = tmp_path / "gate"
    script = [tool_call_body("hold", {"gate": str(gate)}, 500), finish_body("<p>x</p>")]
    with serve(script) as (url, _):
        child = subprocess.run(
            [sys.executable, "-c", _STOPPED_CHILD, str(tmp_path), url, MODEL],
            env=source_pinned_env(),
            capture_output=True,
            text=True,
            timeout=skillopt_sea.STOP_GRACE_SECONDS + 90,
        )
    assert child.returncode == 0 and "stopped" in child.stdout, child.stderr
    assert Path(f"{gate}.held").exists() and not gate.exists()


def test_a_setup_or_a_check_that_fails_is_a_failed_rollout_of_a_batch_that_goes_on(
    tmp_path: Path,
) -> None:
    """The batch's other rollouts are graded, and what every agent spent is counted."""
    sea = _copy_sh_sea(tmp_path)
    evals = _evals(
        tmp_path,
        [
            {"id": "ok", "prompt": "echo ok", "expect": ["ok"]},
            {"id": "no-setup", "prompt": "echo ok", "setup": "exit 3"},
            {"id": "no-check", "prompt": "echo ok", "check": "true\0"},  # cannot be started
        ],
    )
    script = [finish_body("<p>ok</p>"), finish_body("<p>ok</p>"), _patches_body()]
    with serve(script) as (url, requests):
        report = run_optimization(_config(tmp_path, sea, evals, url))
    assert len(requests) == 4  # two agents (the setup that failed started none), two analysts
    assert report["rounds"][0]["best_results"] == {"ok": True, "no-setup": False, "no-check": False}
    rollouts = json.loads((tmp_path / "out" / "round_01" / "train" / "rollouts.json").read_text())
    assert [r["verdict"].split(":")[0] for r in rollouts] == [
        "pass",
        "setup failed",
        "check could not run",
    ]
    assert [r["cost"] > 0 for r in rollouts] == [True, False, True]
    assert report["total_cost"] > rollouts[0]["cost"] + rollouts[2]["cost"]

    # A task whose work directory cannot be made, or whose prompt the target cannot
    # shape, is a failed rollout too: its batch's other rollouts are not lost with it.
    picky = tmp_path / "picky_sea.py"
    picky.write_text(_PICKY_SEA, encoding="utf-8")
    root = tmp_path / "batch"
    root.mkdir()
    (root / "blocked").write_text("a file", encoding="utf-8")
    batch = [
        EvalTask(id="ok", prompt="echo ok", expect=["ok"]),
        EvalTask(id="blocked", prompt="echo ok"),
        EvalTask(id="refused", prompt="refuse"),
    ]
    with serve([finish_body("<p>ok</p>")]) as (url, requests):
        cfg = _config(tmp_path, picky, evals, url)
        results = InProcessEnv().rollouts(load_target(picky), batch, cfg, root)
    assert [(r.passed, r.verdict.split(":")[0]) for r in results] == [
        (True, "pass"),
        (False, "setup failed"),
        (False, "rollout could not start"),
    ]
    assert results[0].cost > 0 and len(requests) == 1


_PICKY_SEA = """
from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return 'p'

    def settings(self, settings):
        return settings | {'tool_profile': 'none'}

    def prompt(self, prompt):
        if prompt == 'refuse':
            raise RuntimeError('no prompt for this task')
        return prompt
"""


@pytest.mark.parametrize("same_path", [True, False])
def test_a_changed_eval_set_starts_over_in_work_directories_of_its_own(
    tmp_path: Path, same_path: bool
) -> None:
    """An eval set edited in place, or another one with the same ids, is measured from scratch.

    Not resumed from the rounds and the spend of the earlier set, and not
    graded on the files its tasks left in their work directories.
    """
    sea = _copy_sh_sea(tmp_path)
    task = {"id": "simple", "prompt": "do nothing", "check": "test -f made"}
    script = [finish_body("<p>done</p>"), _patches_body()]
    with serve(script) as (url, _):
        evals = _evals(tmp_path, [task | {"setup": "touch made"}])
        first = run_optimization(_config(tmp_path, sea, evals, url))
    changed = tmp_path / ("evals.json" if same_path else "other.json")
    changed.write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    with serve(script) as (url, requests):
        second = run_optimization(
            _config(tmp_path, sea, changed, url, max_cost=first["total_cost"])
        )
    assert first["rounds"][0]["best_score"] == 1.0 and len(requests) == 2
    assert second["rounds_done"] == 1 and second["rounds"][0]["best_score"] == 0.0
    log = (tmp_path / "out" / "log.txt").read_text(encoding="utf-8")
    assert log.count(" target=") == 2 and "starting over" in log  # the log goes on, as before


def test_fresh_removes_what_the_earlier_run_made_and_nothing_else(tmp_path: Path) -> None:
    """``fresh`` clears a run's state, log and rounds, by the run's own record of what it
    made; whatever else ``out_dir`` holds stays, a round's name or a log's notwithstanding."""
    sea = _copy_sh_sea(tmp_path)
    evals = _evals(tmp_path, [{"id": "a", "prompt": "echo a", "expect": ["a"]}])
    out = tmp_path / "out"
    others = ("round_notes", "round_01", "round_07")
    for name in others:
        (out / name).mkdir(parents=True)
        (out / name / "mine.txt").write_text("keep", encoding="utf-8")
    (out / "log.txt").write_text("someone else's\n", encoding="utf-8")
    cfg = _config(tmp_path, sea, evals, "http://unused", max_cost=0.0, fresh=True)
    assert run_optimization(cfg)["rounds_done"] == 0  # no earlier run: nothing to clear
    assert run_optimization(cfg)["rounds_done"] == 0  # a run that made a log and no round
    with serve([finish_body("<p>a</p>"), _patches_body()]) as (url, _):
        report = run_optimization(_config(tmp_path, sea, evals, url))
    assert report["rounds_done"] == 1  # in a directory of its own making: ``round_01`` is taken
    assert (out / "round_01_try2" / "train" / "rollouts.json").exists()
    assert run_optimization(cfg)["rounds_done"] == 0
    names = ["log.txt", "log_2.txt", *sorted(others), "state.json"]  # a log of its own name
    assert sorted(p.name for p in out.iterdir()) == names
    assert [sorted(p.name for p in (out / name).iterdir()) for name in others] == [["mine.txt"]] * 3
    assert (out / "log.txt").read_text(encoding="utf-8") == "someone else's\n"
    assert len((out / "log_2.txt").read_text(encoding="utf-8").splitlines()) == 3  # the last run's
    (out / "state.json").write_text("[]", encoding="utf-8")  # not a run's: someone else's file
    with pytest.raises(ValueError, match="not the state of a SkillOpt run"):
        run_optimization(cfg)
    assert (out / "state.json").read_text(encoding="utf-8") == "[]"

    # A log is the run's once the run has made it: a run that ended before its first line
    # recorded no name for someone else's file to take.  And the log beside a state that
    # lists none (of a version that kept no record) is not the run's either.
    other = tmp_path / "other"
    resumed = _config(tmp_path, sea, evals, "http://unused", max_cost=0.0, out_dir=other)
    skillopt_sea.Optimizer(resumed)
    state = json.loads((other / "state.json").read_text(encoding="utf-8"))
    assert state.pop("made") == ["log.txt"]
    assert (other / "log.txt").read_text() == f"skillopt run {state['run']}\n"
    kept = tmp_path / "kept.json"  # the state behind a link: read through it, never written
    kept.write_text(json.dumps(state), encoding="utf-8")
    (other / "state.json").unlink()
    if IS_WINDOWS:  # making a link takes a privilege there: the state is a plain file
        shutil.copy(kept, other / "state.json")
    else:
        (other / "state.json").symlink_to(kept)
    (other / "log.txt").write_text("someone else's\n", encoding="utf-8")
    assert run_optimization(resumed)["rounds_done"] == 0
    assert json.loads(kept.read_text()) == state and not (other / "state.json").is_symlink()
    assert (other / "log.txt").read_text(encoding="utf-8") == "someone else's\n"
    assert len((other / "log_2.txt").read_text(encoding="utf-8").splitlines()) == 3

    # Nor is what was put in the place of a round or a log the run made: it stays.
    third = tmp_path / "third"
    with serve([finish_body("<p>a</p>"), _patches_body()]) as (url, _):
        run_optimization(_config(tmp_path, sea, evals, url, out_dir=third))
    for name in ("round_01", "log.txt"):
        (third / name).rename(third / f"moved_{name}")
    (third / "round_01").mkdir()
    (third / "round_01" / "mine.txt").write_text("keep", encoding="utf-8")
    (third / "log.txt").write_text("someone else's\n", encoding="utf-8")
    idle = _config(tmp_path, sea, evals, "http://unused", max_cost=0.0, out_dir=third)
    run_optimization(idle)
    assert (third / "round_01" / "mine.txt").read_text(encoding="utf-8") == "keep"
    assert (third / "log.txt").read_text(encoding="utf-8") == "someone else's\n"
    idle.fresh = True
    run_optimization(idle)
    assert (third / "round_01" / "mine.txt").exists() and (third / "moved_round_01").is_dir()
    assert (third / "log.txt").read_text(encoding="utf-8") == "someone else's\n"


def _save_until(optimizer: Any, done: threading.Event, saves: list[int]) -> None:
    """Thread body: save *optimizer*'s state until *done*; one entry of *saves* per save made."""
    while not done.is_set():
        optimizer._save()
        saves.append(1)


def test_one_run_at_a_time_per_out_dir_and_status_reads_a_whole_state(tmp_path: Path) -> None:
    """A second run in an ``out_dir`` is refused; ``status`` never reads half a save."""
    sea = _copy_sh_sea(tmp_path)
    evals = _evals(tmp_path, [{"id": "a", "prompt": "echo a", "expect": ["a"]}])
    handler = _gated_handler(held=1)
    outcome: list[Any] = []
    with serve([finish_body("<p>a</p>"), _patches_body()], handler) as (url, _):
        cfg = _config(tmp_path, sea, evals, url)
        args = (threading.Event(), outcome, run_optimization, cfg)
        thread = threading.Thread(target=_run_in_a_tool_call, args=args)
        thread.start()
        try:
            assert handler.started.wait(60)
            # The same directory by another name, where making a link takes no privilege.
            same = tmp_path / "out"
            if not IS_WINDOWS:
                (tmp_path / "link").symlink_to(same)
                same = tmp_path / "link"
            again = _config(tmp_path, sea, evals, url, max_cost=0.0, out_dir=same)
            with pytest.raises(ValueError, match="another optimization is running"):
                run_optimization(again)
            # Another directory, the same target: the two would write one ``.proposed``.
            other = _config(tmp_path, sea, evals, url, max_cost=0.0, out_dir=tmp_path / "other")
            with pytest.raises(ValueError, match="another optimization of .* is running"):
                run_optimization(other)
        finally:
            handler.gate.set()
            thread.join(120)
    assert outcome[0]["rounds_done"] == 1

    optimizer = skillopt_sea.Optimizer(cfg)
    entry = dict(optimizer.state["history"][0], reason="r" * 500)
    optimizer.state["history"] = [entry] * 2000
    done = threading.Event()
    saves: list[int] = []
    saver = threading.Thread(target=_save_until, args=(optimizer, done, saves))
    saver.start()
    try:
        deadline = time.monotonic() + 60
        for read in range(1, 21):  # each after a save more, while the saver writes the next
            while len(saves) < read and time.monotonic() < deadline:
                time.sleep(0.001)
            assert skillopt_sea.status(str(tmp_path / "out")).startswith("target: ")
    finally:
        done.set()
        saver.join(60)
    assert not saver.is_alive() and len(saves) >= 20  # a saver that failed saved no more
