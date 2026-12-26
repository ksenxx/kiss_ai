# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""SkillOpt agent — optimizes the prompt text of a skill or of a SEA against an eval set.

Implements the outer loop of SkillOpt (arXiv 2605.23904) for two kinds of
*target*:

* :class:`SkillTarget` — a ``SKILL.md`` file.  The whole file is the trainable
  text; a rollout runs the default Sorcar agent with the text appended to its
  system prompt.
* :class:`SeaTarget` — a Sorcar Extension Agent (``*_sea.py``).  The trainable
  text is the string constant returned by the SEA class's ``system_prompt``
  method (directly or through a module-level constant).  A candidate is a
  copy of the file with that constant replaced; every other method is kept,
  so a rollout runs the candidate exactly as ``/name`` would.  A candidate is
  rejected before any rollout when it changes anything but that constant.
* :class:`ConstantTarget` — any Python module plus the name of a module-level
  string constant (``--constant SYSTEM_PROMPT``).  The constant's value is the
  trainable text; it may be a ``str.format`` template, and a candidate must
  keep exactly the original's replacement fields.  This is how a SEA whose
  prompt is built inside a class or a function (for example the coding
  SEA, ``src/kiss/agents/seas/coding/coding_sea.py``) is optimized.

One optimization round: roll the current best out on the training batch,
let a failure analyst and a success analyst propose patches over
minibatches of trajectories, let one ranker call merge and rank the patches
(and the previously rejected ones) down to the round's edit budget, apply
them, roll the candidate out on the selection tasks, and accept it only if
its pass rate is strictly higher than the best's.  Accepted text is written
next to the target as ``<target>.proposed``; the target itself is never
modified.

Three ways to run it::

    /skillopt optimize src/kiss/agents/seas/sh/sh_sea.py with
        src/kiss/agents/seas/sh/evals/sh_sea_evals.json for one epoch

    run_agent(agent="skillopt", task="...")           # from another agent

    uv run python -m kiss.agents.seas.skillopt.skillopt_sea \\
        --target src/kiss/agents/seas/sh/sh_sea.py \\
        --evals src/kiss/agents/seas/sh/evals/sh_sea_evals.json \\
        --out-dir <scratch dir>/skillopt/sh_sea --model claude-fable-5-1

Eval set JSON::

    {"rollout": {"web_tools": false, "max_steps": 30},
     "tasks": [{"id": "echo", "prompt": "echo hi", "expect": ["hi"]},
               {"id": "two", "prompt": "seq 1 2", "expect_regex": "1\\\\s*\\\\n\\\\s*2",
                "setup": "touch f", "check": "test -f f", "split": "select"}]}

A task passes when every ``expect`` substring appears in the rollout's
result (HTML tags stripped), ``expect_regex`` matches it, and ``check`` (a
shell command run in the rollout's scratch directory with the result in
``$RESULT``) exits 0.  ``setup`` and ``check`` run under the same shell as
the rollout's ``Bash`` tool (``sh`` on POSIX, Git bash on Windows), so
``touch f`` / ``test -f f`` work everywhere.  A task without any of the
three passes when the rollout finished successfully.  ``split`` is
``train``, ``select`` or absent (both).  Rollouts run in-process with
:class:`SorcarAgent`, so the loop needs no daemon and its spend is folded
into the calling task.

Two optional eval-set entries plug a benchmark in:

* ``"env": {"class": "pkg.module:Class", ...}`` names an :class:`Env`
  subclass (built with the remaining entries as keyword arguments) that
  replaces the in-process rollouts and their grading, e.g. a class that
  runs each task in its own Docker container and grades with the
  benchmark's official harness.
* ``"train_rollouts": "rollouts.json"`` (relative to the eval set) imports
  trajectories of the target's current text — a ``rollouts.json`` as the
  optimizer itself writes — so the analysts can mine an existing
  experiment's failures instead of re-rolling the training batch.  A task
  with an imported trajectory is never rolled out (the env may not even be
  able to run it): the trajectory stands in for it in every round, so give
  such tasks ``split: train`` and keep the selection tasks runnable.

Candidate SEAs are written to scratch directories, so a SEA target must be
self-contained: one that imports sibling modules or reads files next to
``__file__`` fails the pre-rollout gate ("cannot be loaded as a SEA").
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import functools
import hashlib
import html
import importlib
import json
import logging
import math
import os
import queue
import re
import secrets
import shutil
import string
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import Future, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from kiss.agents.seas.base.base_sea import ALLOW, Verdict, WorkerSea
from kiss.agents.sorcar.sea_settings import SeaError
from kiss.agents.sorcar.useful_tools import _popen_kwargs
from kiss.core import stop_signal, tool_interrupt
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model import flatten_content_to_text
from kiss.core.processes import child_environ, kill_process_tree, popen_process_group
from kiss.core.utils import atomic_write_text, substitute_prompt_args

logger = logging.getLogger(__name__)


class SkilloptSea(WorkerSea):
    """The ``/skillopt`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/skillopt help``."""
        return (
            "Optimizes the prompt text of a skill (SKILL.md), of a SEA (its system_prompt() "
            "constant) or of a named module constant against a JSON eval set, writing accepted "
            "text next to the target as `<target>.proposed`; use `/skillopt optimize <target> "
            "with <evals.json> for one epoch`, `run_agent(agent=\"skillopt\", task=...)`, or "
            "`uv run python -m kiss.agents.seas.skillopt.skillopt_sea --target ... --evals ... "
            "--out-dir ... --model ...`."
        )

    def system_prompt(self, system_prompt: str) -> str:
        """Return the agent's base system prompt (:data:`SYSTEM_PROMPT`)."""
        return SYSTEM_PROMPT

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """A worker with the shell tools, on the real checkout, running :data:`SYSTEM_PROMPT`."""
        return settings | {
            "tool_profile": "shell",
        }

    def tools(self, tools: list[Any]) -> list[Any]:
        """Expose the optimizer to the orchestrating model."""
        return tools + [optimize, status]


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------


class Target(ABC):
    """A file carrying a trainable text, and how to roll a candidate text out."""

    kind = ""

    def __init__(self, path: Path) -> None:
        """Bind the target to *path* (resolved; must exist) and read it.

        ``source`` is the file as read now: every text, candidate and
        proposal of the target is made from it, so a run scores and
        proposes one version of the file, whatever edits it meanwhile.
        """
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise ValueError(f"target file not found: {self.path}")
        self.source = self.path.read_text(encoding="utf-8")

    @abstractmethod
    def text(self) -> str:
        """Return the trainable text currently stored in the file."""

    @abstractmethod
    def render(self, text: str) -> str:
        """Return the full file content that carries *text*."""

    @abstractmethod
    def candidate_name(self) -> str:
        """Return the file name a candidate copy is written under."""

    @abstractmethod
    def rollout_kwargs(self) -> dict[str, Any]:
        """Return the ``SorcarAgent.run`` keyword arguments that make a rollout use this file."""

    def validate(self, text: str) -> str:
        """Return why *text* cannot be a candidate, or ``""`` when it can."""
        return ""

    def materialize(self, text: str, dest_dir: Path) -> Target:
        """Write a candidate copy carrying *text* into *dest_dir* and return it as a target."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / self.candidate_name()
        dest.write_text(self.render(text), encoding="utf-8")
        return type(self)(dest)

    def proposal_path(self) -> Path:
        """Return where accepted text is written (``<target>.proposed``)."""
        return self.path.with_name(self.path.name + ".proposed")

    def write_proposal(self, text: str) -> Path:
        """Write the full file carrying *text* to :meth:`proposal_path` and return it.

        A link standing at that name is replaced by the file, never written
        through: it may name the target itself, and whoever else writes the
        target's folder could have the proposal written over a file elsewhere.

        Raises:
            ValueError: When the target file changed since it was read: the
                proposal, made from the file as read, would undo that change.
        """
        if self.path.read_text(encoding="utf-8") != self.source:
            raise ValueError(f"{self.path} changed during the run; run again on the new file")
        path = self.proposal_path()
        atomic_write_text(path, self.render(text), create_mode=0o666, follow_symlink=False)
        return path


class SkillTarget(Target):
    """A ``SKILL.md`` whose whole content is the trainable text."""

    kind = "skill"

    def text(self) -> str:
        """Return the file content."""
        return self.source

    def render(self, text: str) -> str:
        """The file is the text."""
        return text

    def candidate_name(self) -> str:
        """Candidates keep the skill's file name."""
        return self.path.name

    def rollout_kwargs(self) -> dict[str, Any]:
        """Append the skill text to the default agent's system prompt."""
        return {"system_prompt": self.text()}


def _assigned_value(node: ast.stmt, name: str) -> ast.expr | None:
    """Return the value *node* assigns to *name* (``X = ...`` or ``X: str = ...``) or ``None``."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target: ast.expr = node.targets[0]
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        target = node.target
    else:
        return None
    return node.value if isinstance(target, ast.Name) and target.id == name else None


def _prompt_constant(tree: ast.Module) -> ast.Constant:
    """Return the string-constant node the SEA's ``system_prompt`` method returns in *tree*."""
    func = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "system_prompt"),
        None,
    )
    if func is None:
        raise ValueError("no system_prompt() method")
    last = func.body[-1] if func.body else None
    if not isinstance(last, ast.Return) or last.value is None:
        raise ValueError("system_prompt() must end with a return statement")
    value: ast.expr = last.value
    if isinstance(value, ast.Name):
        assigned = [_assigned_value(n, value.id) for n in tree.body]
        values = [v for v in assigned if v is not None]
        if not values:
            raise ValueError(
                f"system_prompt() returns {value.id}, which is not a module-level assignment"
            )
        value = values[-1]
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value
    raise ValueError(
        "system_prompt() must return a string literal or a module-level string constant"
    )


def _string_literal(text: str) -> str:
    """Return a Python literal evaluating to *text* (triple-quoted when multi-line)."""
    body = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    if body.endswith('"'):
        body = body[:-1] + '\\"'
    literal = '"""\\\n' + body + '"""' if "\n" in text else repr(text)
    if ast.literal_eval(literal) != text:
        literal = repr(text)
    return literal


def _splice(source: str, node: ast.Constant, text: str) -> str:
    """Return *source* with the literal at *node* replaced by a literal for *text*."""
    lines = source.splitlines(keepends=True)
    start = sum(len(line.encode()) for line in lines[: node.lineno - 1]) + node.col_offset
    end_lineno = node.end_lineno or node.lineno
    end = sum(len(line.encode()) for line in lines[: end_lineno - 1]) + (node.end_col_offset or 0)
    raw = source.encode()
    return (raw[:start] + _string_literal(text).encode() + raw[end:]).decode()


def _constant_node(tree: ast.Module, name: str) -> ast.Constant:
    """Return the string-literal node of the last module-level assignment to *name* in *tree*."""
    values = [v for v in (_assigned_value(n, name) for n in tree.body) if v is not None]
    if not values:
        raise ValueError(f"no module-level assignment to {name}")
    value = values[-1]
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value
    raise ValueError(f"{name} must be assigned a string literal")


def _fingerprint(source: str, find: Callable[[ast.Module], ast.Constant]) -> str:
    """Return the AST dump of *source* with the constant that *find* locates blanked."""
    tree = ast.parse(source)
    find(tree).value = ""
    return ast.dump(tree)


def _format_fields(text: str) -> set[str]:
    """Return the ``str.format`` field names of *text* (``ValueError`` on unbalanced braces)."""
    return {name for _, name, _, _ in string.Formatter().parse(text) if name is not None}


class SeaTarget(Target):
    """A SEA whose trainable text is the constant returned by ``system_prompt()``."""

    kind = "sea"

    def text(self) -> str:
        """Return the prompt constant's value."""
        return str(_prompt_constant(ast.parse(self.source)).value)

    def render(self, text: str) -> str:
        """Return the file with the prompt constant replaced by *text*."""
        return _splice(self.source, _prompt_constant(ast.parse(self.source)), text)

    def candidate_name(self) -> str:
        """``foo_sea.py`` -> ``foo_candidate.py`` (never a ``*_sea.py`` name)."""
        stem = self.path.stem.removesuffix("_sea")
        return f"{stem}_candidate.py"

    def validate(self, text: str) -> str:
        """Reject text whose candidate does not compile, changes code, or is not returned as is."""
        try:
            candidate = self.render(text)
            compile(candidate, str(self.path), "exec")
            if _fingerprint(candidate, _prompt_constant) != _fingerprint(
                self.source, _prompt_constant
            ):
                return "candidate changes code outside the system_prompt() constant"
        except (SyntaxError, ValueError) as exc:
            return f"candidate does not compile: {exc}"
        from kiss.agents.sorcar.sea_commands import base_system_prompt

        try:
            with tempfile.TemporaryDirectory(prefix="skillopt-") as tmp:
                path = Path(tmp) / self.candidate_name()
                path.write_text(candidate, encoding="utf-8")
                # Loaded as a rollout would load it, base classes included:
                # a candidate copy whose base cannot be imported from a
                # scratch directory is rejected here, not at rollout.
                returned = base_system_prompt(_sea_layers(path), "")
        except Exception as exc:  # noqa: BLE001 - any failure is a gate reason
            return f"candidate cannot be loaded as a SEA: {exc}"
        if returned != text:
            return "candidate's system_prompt() does not return the proposed text"
        return ""

    def rollout_kwargs(self) -> dict[str, Any]:
        """Map the SEA (its base classes included) onto ``SorcarAgent.run`` arguments.

        The composition the daemon applies to a run of the file
        (:func:`~kiss.agents.sorcar.sea_commands.sea_layers` and the
        ``base_*`` functions of that module; ``prompt(task)`` runs once
        per rollout, on the real task), so a rollout evaluates the agent
        the file actually configures.  A target rolled out from
        candidate copies must import its base class by module or name
        it by command name or absolute path (``sea_class``), not by a
        path relative to the file.

        Raises:
            ValueError: When the SEA is broken or its effective
                ``system_prompt`` is empty.
        """
        from kiss.agents.sorcar.sea_commands import (
            base_llm_call_hook,
            base_llm_response_hook,
            base_prompt,
            base_settings,
            base_system_prompt,
            base_tool_call_hook,
            base_tools,
        )

        seas = _sea_layers(self.path)
        try:
            settings = base_settings(seas)
            if not base_system_prompt(seas, "").strip():
                raise ValueError(f"{self.path.name}: system_prompt() returned nothing")
        except SeaError as exc:
            raise ValueError(str(exc)) from exc
        # Every chain starts at ``BaseSea``, so each fold applies (an
        # identity unless ``base_sea.py`` or the SEA changes something);
        # ``prompt`` needs the task, so it stays a callable for the rollout.
        kwargs: dict[str, Any] = {
            "system_prompt_hook": functools.partial(base_system_prompt, seas),
            "prompt": functools.partial(base_prompt, seas),
            "tools_hook": functools.partial(base_tools, seas),
            "llm_call_hook": functools.partial(base_llm_call_hook, seas),
            "tool_call_hook": functools.partial(base_tool_call_hook, seas),
            "llm_response_hook": functools.partial(base_llm_response_hook, seas),
        }
        for setting, key in (
            ("tool_profile", "tool_profile"),
            ("use_web_tools", "web_tools"),
            ("use_memory", "use_memory"),
            ("docker_image", "docker_image"),
            ("model", "model_name"),
            ("model_config", "model_config"),
            ("compaction", "compaction"),
        ):
            if setting in settings:
                kwargs[key] = settings[setting]
        if kwargs.get("tool_profile") == "none":
            kwargs["append_basic_tools"] = False
        return kwargs


def _sea_layers(path: Path) -> list[Any]:
    """Load the SEA at *path* (``sea_commands.sea_layers``); ``ValueError`` when broken."""
    from kiss.agents.sorcar.sea_commands import sea_layers

    try:
        return sea_layers(path)
    except SeaError as exc:
        raise ValueError(str(exc)) from exc


class ConstantTarget(Target):
    """A Python module whose trainable text is the module-level string constant *constant*.

    The constant may be a ``str.format`` template (``"... {workdir} ..."``); a
    candidate must keep exactly the original's replacement fields so the
    module's ``.format(...)`` call keeps working.  Rolled out in-process, the
    text is used as the agent's system prompt; an eval set whose ``env`` runs
    the module's own harness (a container benchmark, say) formats it itself.
    """

    kind = "constant"

    def __init__(self, path: Path, constant: str) -> None:
        """Bind the target to the constant *constant* of the module at *path*."""
        super().__init__(path)
        if not constant.isidentifier():
            raise ValueError(f"constant name must be an identifier, not {constant!r}")
        self.constant = constant

    def _find(self, tree: ast.Module) -> ast.Constant:
        return _constant_node(tree, self.constant)

    def text(self) -> str:
        """Return the constant's value."""
        return str(self._find(ast.parse(self.source)).value)

    def render(self, text: str) -> str:
        """Return the module with the constant replaced by *text*."""
        return _splice(self.source, self._find(ast.parse(self.source)), text)

    def candidate_name(self) -> str:
        """``foo.py`` -> ``foo_candidate.py``."""
        return f"{self.path.stem.removesuffix('_sea')}_candidate.py"

    def materialize(self, text: str, dest_dir: Path) -> Target:
        """Write a candidate module carrying *text* into *dest_dir* and return it as a target."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / self.candidate_name()
        dest.write_text(self.render(text), encoding="utf-8")
        return ConstantTarget(dest, self.constant)

    def validate(self, text: str) -> str:
        """Reject text whose module does not compile, changes code, or breaks the template."""
        try:
            candidate = self.render(text)
            compile(candidate, str(self.path), "exec")
            if _fingerprint(candidate, self._find) != _fingerprint(self.source, self._find):
                return f"candidate changes code outside the {self.constant} constant"
        except (SyntaxError, ValueError) as exc:
            return f"candidate does not compile: {exc}"
        try:
            fields = _format_fields(text)
        except ValueError as exc:
            return f"candidate is not a valid format template: {exc}"
        original = _format_fields(self.text())
        if fields != original:
            return (
                f"candidate changes the template's replacement fields: "
                f"{sorted(fields)} != {sorted(original)}"
            )
        try:
            text.format(**dict.fromkeys(fields, ""))
        except (ValueError, KeyError, IndexError, AttributeError) as exc:
            return f"candidate is not a valid format template: {exc}"
        return ""

    def rollout_kwargs(self) -> dict[str, Any]:
        """Use the constant as the agent's system prompt."""
        return {"base_system_prompt": self.text()}


def load_target(path: str | Path, constant: str = "") -> Target:
    """Return the target for *path*: a :class:`ConstantTarget` when *constant* names a
    module-level string, else the :class:`SeaTarget` (``.py``) or :class:`SkillTarget` (``.md``)."""
    p = Path(path)
    if constant:
        return ConstantTarget(p, constant)
    if p.suffix == ".py":
        return SeaTarget(p)
    if p.suffix == ".md":
        return SkillTarget(p)
    raise ValueError(f"unsupported target {p}: expected a *.py SEA or a SKILL.md")


# --------------------------------------------------------------------------
# Eval set and verification
# --------------------------------------------------------------------------


@dataclass
class EvalTask:
    """One eval task: a prompt for the agent and how to grade its result."""

    id: str
    prompt: str
    expect: list[str] = field(default_factory=list)
    expect_regex: str = ""
    check: str = ""
    setup: str = ""
    split: str = ""


@dataclass
class EvalSet:
    """A loaded eval set.

    ``rollout`` holds the ``SorcarAgent.run`` defaults of in-process rollouts;
    ``env`` is ``{"class": "module:Class", ...kwargs}`` naming an :class:`Env`
    that replaces them (``None`` for in-process rollouts); ``train_rollouts``
    are imported trajectories of the target's original text; a task with
    one is never rolled out, the trajectory is its training rollout.
    """

    tasks: list[EvalTask]
    rollout: dict[str, Any] = field(default_factory=dict)
    env: dict[str, Any] | None = None
    train_rollouts: list[Rollout] = field(default_factory=list)


def load_evals(path: Path) -> EvalSet:
    """Load the eval set at *path* (a ``{"tasks": [...], ...}`` object or a bare task list)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        data = {"tasks": data}
    raw_tasks = data["tasks"]
    tasks: list[EvalTask] = []
    for i, item in enumerate(raw_tasks):
        expect = item.get("expect", [])
        if isinstance(expect, str):
            expect = [expect]
        tasks.append(
            EvalTask(
                id=str(item.get("id") or f"task{i + 1}"),
                prompt=str(item["prompt"]),
                expect=[str(e) for e in expect],
                expect_regex=str(item.get("expect_regex", "")),
                check=str(item.get("check", "")),
                setup=str(item.get("setup", "")),
                split=str(item.get("split", "")),
            )
        )
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("eval task ids must be unique")
    _check_work_dirs([t.id for t in tasks])
    for task in tasks:
        if task.split not in ("", "train", "select"):
            raise ValueError(f"task {task.id}: split must be train, select or absent")
        try:
            re.compile(task.expect_regex)
        except re.error as exc:
            raise ValueError(f"task {task.id}: expect_regex does not compile: {exc}") from exc
    env = data.get("env")
    if env is not None and not (isinstance(env, dict) and ":" in str(env.get("class", ""))):
        raise ValueError('env must be an object with a "class": "module:Class" entry')
    imported: list[Rollout] = []
    if data.get("train_rollouts"):
        rollouts_path = Path(path).parent / str(data["train_rollouts"])
        imported = load_rollouts(rollouts_path)
        train_ids = {t.id for t in tasks if t.split == "train"}
        unknown = sorted({r.task_id for r in imported} - train_ids)
        if unknown:
            # An imported trajectory never counts as a selection rollout: it
            # describes the original text, not the candidate under test.
            raise ValueError(
                f"train_rollouts must name tasks with split 'train'; not so: {unknown[:5]}"
            )
    return EvalSet(tasks, dict(data.get("rollout", {})), env, imported)


def _check_work_dirs(ids: list[str]) -> None:
    """Refuse task ids whose rollouts would not each work in a directory of their own.

    A rollout works in ``<work root>/<task id>``, beside the batch's
    ``rollouts.json``: the id must name a directory under that root which
    is not another task's (whatever the letters' case), nor inside one,
    nor that file.  It has neither a root nor a drive: on Windows ``/x``
    and ``C:x`` are not absolute, yet the work root joined with them is
    ``C:\\x`` and a directory of drive ``C:``.  It goes up nowhere
    (``..``): ``mkdir`` makes every directory an id names on its way,
    ``rollouts.json`` for ``rollouts.json/../one``.

    Raises:
        ValueError: Naming the id, or the two ids, at fault.
    """
    seen: dict[tuple[str, ...], str] = {}
    for task_id in ids:
        parts = Path(os.path.normpath(task_id.casefold())).parts
        up = ".." in Path(task_id).parts
        if Path(task_id).anchor or up or not parts or parts[0] == "rollouts.json":
            raise ValueError(f"task id {task_id!r} does not name a work directory of its own")
        for other, other_id in seen.items():
            if parts[: len(other)] == other or other[: len(parts)] == parts:
                raise ValueError(f"tasks {other_id!r} and {task_id!r} would share a work directory")
        seen[parts] = task_id


def load_rollouts(path: Path) -> list[Rollout]:
    """Load a ``rollouts.json`` (a list of :class:`Rollout` dicts, as the optimizer writes them)."""
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Rollout(**item) for item in items]


def plain_text(result: str) -> str:
    """Strip HTML tags and entities from a rollout result."""
    # A tag ends at a ">": scanning only up to the last one keeps a run of "<" with no
    # ">" after it from being retried to the end of the text at every "<" (quadratic).
    end = result.rfind(">") + 1
    return html.unescape(re.sub(r"<[^>]+>", "", result[:end]) + result[end:])


def verify(task: EvalTask, result: str, success: bool, work_dir: Path) -> tuple[bool, str]:
    """Grade *result* for *task*; return ``(passed, verdict)``."""
    text = plain_text(result)
    missing = [e for e in task.expect if e not in text]
    if missing:
        return False, f"missing expected text: {missing!r}"
    if task.expect_regex:
        search = _bounded(
            f"expect_regex {task.expect_regex!r}",
            json.dumps([task.expect_regex, text]),
            args=[sys.executable, "-P", "-c", _REGEX_SEARCH],
        )
        search.check_returncode()
        if search.stdout.strip() != "True":
            return False, f"regex {task.expect_regex!r} did not match"
    if task.check:
        env = {**child_environ(), "RESULT": text, "SUCCESS": "1" if success else "0"}
        proc = _shell(task.check, work_dir, env)
        if proc.returncode != 0:
            return (
                False,
                f"check exited {proc.returncode}: {(proc.stdout + proc.stderr).strip()[:300]}",
            )
    if not (task.expect or task.expect_regex or task.check) and not success:
        return False, "rollout did not finish successfully"
    return True, "pass"


# --------------------------------------------------------------------------
# Rollouts
# --------------------------------------------------------------------------


@dataclass
class Rollout:
    """The outcome of running one candidate on one task."""

    task_id: str
    passed: bool
    verdict: str
    result: str
    success: bool
    trajectory: list[dict[str, str]]
    cost: float
    tokens: int
    steps: int
    error: str = ""


@dataclass
class OptimizeConfig:
    """Everything one optimization run needs."""

    target: Path
    evals: Path
    out_dir: Path
    model: str
    optimizer_model: str = ""
    model_config: dict[str, Any] | None = None
    epochs: int = 1
    batch_size: int = 40
    edit_budget: int = 4
    edit_floor: int = 2
    minibatch: int = 8
    max_workers: int = 4
    rollout_budget: float = 1.0
    max_steps: int = 30
    max_cost: float = 20.0
    fresh: bool = False
    trajectory_chars: int = 3000
    trajectory_total_chars: int = 20000
    constant: str = ""


STOPPED = "stopped"
"""The error of a rollout that the Stop of its batch ended, or kept from starting."""

STOP_POLL_SECONDS = 0.2
"""Seconds between two looks of a wait at the Stop: a batch's, a ``setup``'s or a ``check``'s."""

STOP_GRACE_SECONDS = 10.0
"""Seconds a stopped batch waits for the rollouts still running to end with their agents."""

SHELL_SECONDS = 120.0
"""Seconds a task's ``setup`` or ``check`` command may run."""


def _unrun(task: EvalTask, error: str) -> Rollout:
    """Return the failed rollout of a *task* whose agent never ran: nothing was spent."""
    trajectory = [{"role": "result", "text": error}]
    return Rollout(task.id, False, error, "", False, trajectory, 0.0, 0, 0, error)


def _failure(step: str, exc: Exception) -> str:
    """Name what ended a rollout's *step*: the Stop of its thread when there is one, else *exc*."""
    return STOPPED if stop_signal.stop_requested() else f"{step}: {type(exc).__name__}: {exc}"


_REGEX_SEARCH = "import json, re, sys; p, t = json.load(sys.stdin); print(bool(re.search(p, t)))"
"""The child that searches a task's ``expect_regex`` in a result: ``[pattern, text]`` on stdin.

In a process of its own: a pattern that backtracks for minutes holds the
GIL, so no thread of this process could stop it, nor see a Stop."""


def _shell(
    command: str, work_dir: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a task's ``setup`` or ``check`` *command* in *work_dir*; return it with its output.

    Under the shell of the ``Bash`` tool, bounded as :func:`_bounded` says.
    """
    return _bounded(command, None, **_popen_kwargs(command), cwd=work_dir, env=env)


def _bounded(name: str, stdin: str | None, **popen: Any) -> subprocess.CompletedProcess[str]:
    """Run the child *popen* describes, fed *stdin*; return it with its output.

    The child runs in a process group of its own, and the wait looks at
    the calling thread's Stop every :data:`STOP_POLL_SECONDS`: at the
    Stop, or after :data:`SHELL_SECONDS`, the child is killed together
    with everything it started.  After a Stop it is not started at all.

    Raises:
        subprocess.TimeoutExpired: When the child (*name* in the error)
            was killed, or was not started because of the Stop.
        OSError: When the child could not be started.
    """
    if stop_signal.stop_requested():  # since the caller looked: its mkdir, its regex
        raise subprocess.TimeoutExpired(name, SHELL_SECONDS)
    with popen_process_group(
        **popen,
        stdin=None if stdin is None else subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    ) as proc:
        deadline = time.monotonic() + SHELL_SECONDS
        while True:
            try:
                stdout, stderr = proc.communicate(stdin, timeout=STOP_POLL_SECONDS)
                return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
            except subprocess.TimeoutExpired as exc:
                stdin = None  # a later slice goes on feeding it: it takes no new input
                if stop_signal.stop_requested() or time.monotonic() >= deadline:
                    kill_process_tree(proc)
                    exc.cmd, exc.timeout = name, SHELL_SECONDS  # not the last slice's
                    raise


def _parse_result(raw: str) -> tuple[bool, str]:
    """Split an agent's YAML result into ``(success, summary)``; raw text when not YAML."""
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError:
        data = None
    if isinstance(data, dict) and "summary" in data:
        return bool(data.get("success", True)), str(data.get("summary") or "")
    return True, raw


def _message_summary(message: Any, limit: int) -> dict[str, str]:
    """Reduce one provider message to ``{"role", "text"}`` for the analysts."""
    if not isinstance(message, dict):
        return {"role": "?", "text": str(message)[:limit]}
    text = flatten_content_to_text(message.get("content"))
    for call in message.get("tool_calls") or []:
        fn = call.get("function", call) if isinstance(call, dict) else {}
        text += f"\n[call {fn.get('name', '?')}] {fn.get('arguments', '')}"
    return {"role": str(message.get("role", "?")), "text": text[:limit]}


class _TrajectoryRecorder:
    """Rollout hooks that keep a compact transcript: prompts, tool calls and tool results.

    ``KISSAgent`` hands ``llm_call_hook`` only the messages added since the
    previous call (the prompt, then tool results), never the assistant turn,
    so the assistant's decisions are captured through ``tool_call_hook``.
    The target's own hooks, if any, still run after the recording.
    """

    def __init__(self, limit: int, inner_llm_hook: Any, inner_tool_hook: Any) -> None:
        self.trajectory: list[dict[str, str]] = []
        self.limit = limit
        self.inner_llm_hook = inner_llm_hook
        self.inner_tool_hook = inner_tool_hook

    def __call__(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Record *messages* (the ``llm_call_hook``), then defer to the target's hook."""
        for message in messages:
            if not (isinstance(message, dict) and message.get("role") == "system"):
                self.trajectory.append(_message_summary(message, self.limit))
        return self.inner_llm_hook(messages) if self.inner_llm_hook is not None else messages

    def tool_call(self, name: str, args: dict[str, Any]) -> Verdict:
        """Record a tool call (the ``tool_call_hook``), then defer to the target's hook."""
        rendered = json.dumps(args, ensure_ascii=False, default=str)
        self.trajectory.append(
            {"role": "assistant", "text": f"[call {name}] {rendered}"[: self.limit]}
        )
        return self.inner_tool_hook(name, args) if self.inner_tool_hook is not None else ALLOW


def run_rollout(
    target: Target,
    task: EvalTask,
    cfg: OptimizeConfig,
    work_dir: Path,
    defaults: dict[str, Any] | None = None,
    started: list[Any] | None = None,
) -> Rollout:
    """Run *task* against *target* in-process inside *work_dir* and grade it.

    *defaults* is the eval set's ``rollout`` object (``SorcarAgent.run``
    keyword arguments plus ``max_steps``); the target's own settings override
    it.  A target that defines ``prompt(task)`` shapes the task's prompt with
    it; a ``prompt_suffix`` the defaults name is appended after that and
    recorded on the run so the target's ``run_agent`` sub-tasks inherit it.

    A task whose work directory or ``setup`` fails, whose prompt the
    target cannot shape, whose agent crashes or whose check cannot run is
    a failed rollout, not an exception: the batch's other rollouts,
    and what they spent, are not lost with it.  So is one the calling
    thread's Stop (:mod:`kiss.core.stop_signal`) ended, which keeps what
    its agent spent, or kept from starting.  The agent is appended to
    *started* before it runs: a caller that no longer waits for the
    rollout reads there what it has spent.
    """
    from kiss.agents.sorcar.sorcar_agent import SorcarAgent, _live_agent_usage

    if stop_signal.stop_requested():
        return _unrun(task, STOPPED)
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        if task.setup:
            _shell(task.setup, work_dir).check_returncode()
    except Exception as exc:  # noqa: BLE001 - a setup that fails is a failed rollout
        return _unrun(task, _failure("setup failed", exc))
    if task.setup and stop_signal.stop_requested():  # no agent starts after it
        return _unrun(task, STOPPED)
    kwargs: dict[str, Any] = {"web_tools": False, "is_parallel": False, "use_memory": False}
    kwargs.update(defaults or {})
    try:
        kwargs.update(target.rollout_kwargs())
        prompt_suffix = str(kwargs.pop("prompt_suffix", ""))
        prompt_fn = kwargs.pop("prompt", None)
        prompt = str(prompt_fn(task.prompt)) if callable(prompt_fn) else task.prompt
    except Exception as exc:  # noqa: BLE001 - so is a target that cannot shape the task
        return _unrun(task, _failure("rollout could not start", exc))
    prompt += prompt_suffix
    if stop_signal.stop_requested():  # while the target's prompt() ran: no agent starts after it
        return _unrun(task, STOPPED)
    record = _TrajectoryRecorder(
        cfg.trajectory_chars, kwargs.pop("llm_call_hook", None), kwargs.pop("tool_call_hook", None)
    )
    trajectory = record.trajectory
    agent = SorcarAgent(f"skillopt rollout {task.id}")
    if started is not None:
        started.append(agent)
    error = ""
    success, summary = False, ""
    try:
        raw = agent.run(
            model_name=kwargs.pop("model_name", cfg.model),
            prompt_template=prompt,
            work_dir=str(work_dir),
            max_steps=int(kwargs.pop("max_steps", cfg.max_steps)),
            max_budget=cfg.rollout_budget,
            model_config=kwargs.pop("model_config", cfg.model_config),
            verbose=False,
            llm_call_hook=record,
            tool_call_hook=record.tool_call,
            prompt_suffix=prompt_suffix,
            **kwargs,
        )
        success, summary = _parse_result(raw)
    except Exception as exc:  # noqa: BLE001 - a crashed rollout is a failed rollout
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("rollout %s crashed: %s", task.id, error)
    except KeyboardInterrupt:
        if not stop_signal.stop_requested():
            raise
        error = STOPPED
    cost, tokens, steps = _live_agent_usage(agent)
    if not error and stop_signal.stop_requested():
        error = STOPPED  # as the agent ended: no check starts after it
    trajectory.append({"role": "result", "text": (error or summary)[: cfg.trajectory_chars]})
    passed, verdict = False, error
    if not error:
        try:
            passed, verdict = verify(task, summary, success, work_dir)
        except Exception as exc:  # noqa: BLE001 - a check that cannot run is a failed check
            error = verdict = _failure("check could not run", exc)
    return Rollout(
        task.id, passed, verdict, summary, success, trajectory, cost, tokens, steps, error
    )


class Env(ABC):
    """Where a candidate is rolled out on eval tasks and how the rollouts are graded."""

    @abstractmethod
    def rollouts(
        self, target: Target, tasks: list[EvalTask], cfg: OptimizeConfig, work_root: Path
    ) -> list[Rollout]:
        """Roll *target* out on *tasks*; return one :class:`Rollout` per task, in task order.

        Per-task artifacts (scratch directories, logs) go under *work_root*.
        """


class _BatchStop(threading.Event):
    """The Stop of a batch's workers: set at the batch's end, and once a Stop of its caller is.

    The workers, on threads of their own, see neither the Stop of the task
    the batch was called in nor that of its tool call.  This one event
    stands for both wherever a worker asks whether it was stopped: the
    answer is the callers' as of that moment, not as of the last look
    the waiting caller took at them.
    """

    def __init__(self, callers: list[threading.Event]) -> None:
        """*callers* are the Stops of the thread the batch was called on."""
        super().__init__()
        self.callers = callers

    def is_set(self) -> bool:
        """Whether the batch was stopped; a Stop of a caller found now is passed on to waiters."""
        if not super().is_set() and any(stop.is_set() for stop in self.callers):
            self.set()
        return super().is_set()


def _work(
    halt: _BatchStop, jobs: queue.SimpleQueue[tuple[Future[Rollout], tuple[Any, ...]]]
) -> None:
    """Run the rollouts waiting in *jobs*, one after another, on a thread whose Stop is *halt*.

    The body of a batch's worker thread.  The thread is a daemon: a
    rollout that does not end with the Stop (:meth:`InProcessEnv.rollouts`)
    must not keep the process from exiting, as a pool's thread did,
    which the interpreter joins at its exit.
    """
    stop_signal.set_thread_stop_event(halt)
    while True:
        try:
            future, args = jobs.get_nowait()
        except queue.Empty:
            return
        try:
            future.set_result(run_rollout(*args))
        except BaseException as exc:  # noqa: BLE001 - raised where the batch reads the result
            future.set_exception(exc)


def _left_running(task: EvalTask, started: list[Any]) -> Rollout:
    """Return the stopped rollout of a *task* that a batch no longer waits for.

    It carries what the task's agent (*started*; empty when none ran)
    has spent by now, so that spend is charged with the batch's.
    """
    from kiss.agents.sorcar.sorcar_agent import _live_agent_usage

    rollout = _unrun(task, STOPPED)
    if started:
        rollout.cost, rollout.tokens, rollout.steps = _live_agent_usage(started[0])
    return rollout


def _live_lease(work_root: Path) -> Path:
    """Return the lock file a batch in *work_root* holds while a rollout it left behind runs."""
    return work_root.with_name(work_root.name + ".live")


class _Lease:
    """The lock on ``<work_root>.live`` a batch holds until the last of *futures* is done.

    Released by the done callback of that future, on whatever thread
    finishes it: no thread waits for it.
    """

    def __init__(self, work_root: Path, futures: list[Future[Rollout]]) -> None:
        self.left = set(futures)
        self.guard = threading.Lock()
        self.lock = contextlib.ExitStack()
        self.lock.enter_context(exclusive_file_lock(_live_lease(work_root)))
        for future in futures:
            future.add_done_callback(self.done)

    def done(self, future: Future[Rollout]) -> None:
        """Note that *future* is done; release the lock when it was the last."""
        with self.guard:
            self.left.discard(future)
            if not self.left:
                self.lock.close()


def _batch_over(halt: _BatchStop, futures: list[Future[Rollout]]) -> bool:
    """Whether a batch is over: stopped (*halt*), or its *futures* all done after one more slice.

    One step of the batch's wait, taken without an injected exception
    (``tool_interrupt.call_without_injection``): raised inside the lock
    of the event or of the wait, it left the lock held and a worker
    blocked on it for good.
    """
    return halt.is_set() or not wait(futures, STOP_POLL_SECONDS).not_done


class InProcessEnv(Env):
    """Rollouts with :class:`SorcarAgent` in this process, graded by the tasks' own rules."""

    def __init__(self, defaults: dict[str, Any] | None = None) -> None:
        """*defaults* is the eval set's ``rollout`` object."""
        self.defaults = defaults or {}

    def rollouts(
        self, target: Target, tasks: list[EvalTask], cfg: OptimizeConfig, work_root: Path
    ) -> list[Rollout]:
        """Run :func:`run_rollout` for every task, ``cfg.max_workers`` at a time.

        The Stop of the calling thread's task, or of the tool call it is
        in, ends the batch: the workers, which cannot see either, are
        handed one Stop that stands for both (:class:`_BatchStop`).  It
        ends the agents running and keeps every other setup, agent and
        check from starting.  Those rollouts are returned as failed
        (:data:`STOPPED`), with what they spent.  The batch waits
        :data:`STOP_GRACE_SECONDS` for them: a rollout still running
        then (a tool of the target that does not watch for a Stop) is
        left behind in its work directory and returned as stopped too,
        with what its agent had spent by then.  Until the last such
        rollout ends, the batch keeps a lock on ``<work_root>.live``:
        the directory is in use, which a run that clears what an
        earlier one made asks before it removes it.
        """
        events = (
            stop_signal.get_thread_stop_event(),
            tool_interrupt.current_tool_interrupt_event(),
        )
        halt = _BatchStop([event for event in events if event is not None])
        jobs: queue.SimpleQueue[tuple[Future[Rollout], tuple[Any, ...]]] = queue.SimpleQueue()
        futures: list[Future[Rollout]] = [Future() for _ in tasks]
        agents: list[list[Any]] = [[] for _ in tasks]
        for future, task, started in zip(futures, tasks, agents, strict=True):
            jobs.put((future, (target, task, cfg, work_root / task.id, self.defaults, started)))
        try:
            for _ in range(min(len(tasks), max(1, cfg.max_workers))):
                worker = threading.Thread(target=_work, args=(halt, jobs), daemon=True)
                tool_interrupt.call_without_injection(worker.start)
            while not tool_interrupt.call_without_injection(_batch_over, halt, futures):
                pass
            # At once, unless the batch was stopped: then the agents running end with it.
            tool_interrupt.call_without_injection(wait, futures, STOP_GRACE_SECONDS)
            return [
                future.result() if future.done() else _left_running(task, started)
                for future, task, started in zip(futures, tasks, agents, strict=True)
            ]
        finally:
            halt.set()  # whatever ended the wait, no rollout starts behind it
            with contextlib.suppress(queue.Empty):
                while True:  # nor is one waiting for a worker: none may take it
                    jobs.get_nowait()[0].cancel()
            left = [future for future in futures if not future.done()]
            if left:
                _Lease(work_root, left)


def make_env(spec: dict[str, Any] | None, defaults: dict[str, Any]) -> Env:
    """Build the eval set's :class:`Env`: ``spec["class"]`` (``module:Class``) with the
    remaining entries as keyword arguments, or :class:`InProcessEnv` when *spec* is ``None``."""
    if not spec:
        return InProcessEnv(defaults)
    kwargs = dict(spec)
    module_name, _, class_name = str(kwargs.pop("class")).partition(":")
    env = getattr(importlib.import_module(module_name), class_name)(**kwargs)
    if not isinstance(env, Env):
        raise ValueError(f"{module_name}:{class_name} is not an Env")
    return env


# --------------------------------------------------------------------------
# Patches and analysts
# --------------------------------------------------------------------------


@dataclass
class Patch:
    """One edit: ``add`` after *anchor* (at the end if empty), ``replace`` it, or ``delete`` it."""

    op: str
    anchor: str
    text: str
    rationale: str = ""


def parse_patches(reply: str) -> list[Patch]:
    """Extract the ``{"patches": [...]}`` object from a model reply; ``[]`` when absent."""
    start = reply.find("{")
    while start != -1:
        try:
            data, _ = json.JSONDecoder().raw_decode(reply[start:])
        except json.JSONDecodeError:
            start = reply.find("{", start + 1)
            continue
        if isinstance(data, dict) and isinstance(data.get("patches"), list):
            patches = []
            for item in data["patches"]:
                if not isinstance(item, dict) or item.get("op") not in ("add", "replace", "delete"):
                    continue
                patches.append(
                    Patch(
                        op=str(item["op"]),
                        anchor=str(item.get("anchor", "")),
                        text=str(item.get("text", "")),
                        rationale=str(item.get("rationale", "")),
                    )
                )
            return patches
        start = reply.find("{", start + 1)
    return []


def apply_patch(text: str, patch: Patch) -> str | None:
    """Return *text* with *patch* applied, or ``None`` when its anchor is missing."""
    if patch.op == "add":
        if not patch.anchor:
            return text.rstrip("\n") + "\n" + patch.text.strip("\n") + "\n"
        if patch.anchor not in text:
            return None
        return text.replace(patch.anchor, patch.anchor + patch.text, 1)
    if patch.anchor not in text:
        return None
    return text.replace(patch.anchor, patch.text if patch.op == "replace" else "", 1)


def edit_budget(round_index: int, total_rounds: int, initial: int, floor: int) -> int:
    """Cosine-decay the per-round edit budget from *initial* to *floor*."""
    if total_rounds <= 1 or initial <= floor:
        return initial
    progress = round_index / (total_rounds - 1)
    return math.floor(floor + (initial - floor) * 0.5 * (1 + math.cos(math.pi * progress)) + 0.5)


PATCH_FORMAT = """\
Reply with one JSON object and nothing else:
{"patches": [{"op": "add" | "replace" | "delete",
              "anchor": "<exact substring of the current text; empty + op=add appends at the end>",
              "text": "<new text; empty for delete>",
              "rationale": "<one sentence>"}]}
Anchors must be copied verbatim from the current text. Propose at most {max_patches}
patches, each a self-contained instruction the agent can follow. Do not restate what the
text already says. Prefer short, general rules over task-specific ones. Do not mention
specific eval tasks by their exact command, and do not hard-code expected answers."""

FAILURE_ANALYST_PROMPT = """\
You improve an AI agent's instructions. Below are its current instruction text and
trajectories of tasks it FAILED. Find what the instructions lack or get wrong that
allowed these failures, and propose patches to make the agent pass tasks like these
without hurting other tasks.

# Current instruction text
<<<
{text}
>>>

# Failed trajectories
{trajectories}

{format}"""

SUCCESS_ANALYST_PROMPT = """\
You improve an AI agent's instructions. Below are its current instruction text and
trajectories of tasks it PASSED. Distill what made them work into guidance the text
lacks, and remove or tighten redundant or confusing wording. Propose nothing when the
text is already right for these tasks.

# Current instruction text
<<<
{text}
>>>

# Passed trajectories
{trajectories}

{format}"""

RANKER_PROMPT = """\
Several analysts proposed patches for an AI agent's instruction text. Select and merge
at most {budget} patches most likely to raise the agent's pass rate on tasks like the
eval set's. Merge overlapping patches into one; drop duplicates, patches that conflict
with each other, and patches equivalent to ones rejected before (they did not improve
the pass rate when tried). Keep anchors exact.

# Current instruction text
<<<
{text}
>>>

# Current pass rate on the selection tasks: {score}

# Eval tasks and the current text's verdict on each
{verdicts}

# Proposed patches
{patches}

# Previously rejected patches
{rejected}

{format}"""


def _clip(text: str, limit: int) -> str:
    """Return *text* when it fits *limit*, else its head and tail around an omission mark."""
    if len(text) <= limit:
        return text
    limit = max(limit, 0)
    head = int(limit * 0.6)
    tail = len(text) - (limit - head)
    return f"{text[:head]}\n  [... {len(text) - limit} characters omitted ...]\n{text[tail:]}"


def _format_trajectories(
    rollouts: list[Rollout], tasks: dict[str, EvalTask], limit: int = 20000
) -> str:
    """Render *rollouts* for an analyst, each trajectory clipped to *limit* characters."""
    parts = []
    for r in rollouts:
        task = tasks[r.task_id]
        steps = _clip("\n".join(f"  [{m['role']}] {m['text']}" for m in r.trajectory), limit)
        parts.append(
            f"## Task {r.task_id}\nprompt: {task.prompt}\nverdict: {r.verdict}\n"
            f"steps={r.steps} cost=${r.cost:.4f}\n{steps}"
        )
    return "\n\n".join(parts)


def _format_patches(patches: list[Patch]) -> str:
    return json.dumps([asdict(p) for p in patches], indent=1)


def _distinct(patches: list[Patch]) -> list[Patch]:
    """Keep the first patch for every ``(op, anchor)`` pair, preserving order."""
    seen: set[tuple[str, str]] = set()
    unique: list[Patch] = []
    for patch in patches:
        if (patch.op, patch.anchor) not in seen:
            seen.add((patch.op, patch.anchor))
            unique.append(patch)
    return unique


def _chunks(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), max(1, size))]


# --------------------------------------------------------------------------
# Optimizer
# --------------------------------------------------------------------------


def _calling_agent() -> Any:
    """Return the Sorcar agent whose task thread is running this code, or ``None``."""
    try:
        from kiss.server.agent_state import current_agent
    except Exception:  # noqa: BLE001 - not running inside the daemon
        return None
    return current_agent()


def _attribute(
    parent: Any,
    cost: float,
    tokens: int,
    steps: int,
    model: str = "",
    binding: tuple[Any, str] | None = None,
    parts: tuple[tuple[str, float, int], ...] = (),
) -> None:
    """Fold a rollout's or analyst's spend into *parent* (no-op without a parent).

    An analyst call names its *model*: it is charged as a side call of the
    task (bound by *binding*, filed under *model* in the Spend panel, no
    step), as a ``decide`` call is: ONE charge of its whole spend, filed
    by the models of *parts* (``(model, usd, tokens)``) when the call
    paid two.  A rollout's spend is folded whole.
    """
    if parent is None or cost <= 0 and tokens <= 0:
        return
    if model:
        from kiss.agents.sorcar.sorcar_agent import _attribute_side_call_usage

        _attribute_side_call_usage(parent, model, cost, tokens, binding, parts)
        return
    from kiss.agents.sorcar.sorcar_agent import _attribute_sub_usage

    _attribute_sub_usage(parent, cost, tokens, steps)


_RESUME_KEYS = ("target", "evals", "task_ids", "original_text", "identity")
"""State fields that must match for ``state.json`` to be resumed."""

_STATE_KEYS = ("target", "evals", "original_text", "best_text", "rounds_done", "history")
"""Fields every ``state.json`` of a run has had: a file without them is not a run's state."""

_ROUND_DIR = re.compile(r"round_(\d+)(?:_try\d+)?")
"""The name of a round's artifact directory (:meth:`Optimizer._round_dir`); group 1 its round."""

_LOG_FILE = re.compile(r"log(?:_\d+)?\.txt")
"""The name of a run's log in ``out_dir``: ``log.txt``, or ``log_N.txt`` when that was taken."""


def _in_use(round_dir: Path) -> bool:
    """Whether a rollout that a stopped batch left running still works under *round_dir*.

    In this process or another: its batch holds the lock of the work
    root it is in until it ends (:meth:`InProcessEnv.rollouts`).
    """
    for lease in round_dir.glob("*.live"):
        with exclusive_file_lock(lease, blocking=False) as free:
            if not free:
                return True
    return False


def _file_id(path: Path) -> list[int] | None:
    """Return what tells the file now at *path* from any other written there, or ``None``.

    Its inode and the time of its last change: a file put in its place
    since, the same text included, has another.
    """
    try:
        info = path.stat()
    except OSError:
        return None
    return [info.st_ino, info.st_mtime_ns]


_RUN_MARK = ".skillopt_run"
"""The file in a round directory that names the run that made it (:func:`_run_mark`)."""


def _run_mark(run: str) -> str:
    """Return the line that says the run whose mark (state ``run``) is *run* made a file.

    The first line of the run's log and the text of the :data:`_RUN_MARK`
    of each of its round directories.
    """
    return f"skillopt run {run}\n"


def _made_by(path: Path, run: str) -> bool:
    """Whether *path* is the log or round directory the run marked *run* made there.

    Not a link, nor whatever was put in its place since: it carries no mark,
    or another run's.
    """
    try:
        if path.is_symlink():
            return False
        mark = path / _RUN_MARK if path.is_dir() else path
        with mark.open(encoding="utf-8", errors="replace") as fh:
            return fh.readline() == _run_mark(run)
    except OSError:
        return False


class Optimizer:
    """Runs SkillOpt rounds for one target and eval set, persisting state in ``out_dir``."""

    def __init__(self, cfg: OptimizeConfig, parent: Any = None) -> None:
        """Load the target, the eval set and any earlier state under ``cfg.out_dir``."""
        self.cfg = cfg
        self.parent = parent
        self.target = load_target(cfg.target, cfg.constant)
        evals = load_evals(cfg.evals)
        self.tasks = evals.tasks
        self.env = make_env(evals.env, evals.rollout)
        self.imported = {r.task_id: r for r in evals.train_rollouts}
        self.tasks_by_id = {t.id: t for t in self.tasks}
        self.train = [t for t in self.tasks if t.split != "select"]
        self.select = [t for t in self.tasks if t.split != "train"]
        if not self.train or not self.select:
            raise ValueError("the eval set needs at least one train task and one selection task")
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = cfg.out_dir / "state.json"
        original = self.target.text()
        self.state: dict[str, Any] = {
            "target": str(self.target.path),
            "kind": self.target.kind,
            "evals": str(cfg.evals.resolve()),
            "task_ids": [t.id for t in self.tasks],
            # What a round measures besides the text: the eval set as loaded (its imported
            # rollouts included), the target's kind, constant and the rest of its file.
            "identity": hashlib.sha256(
                json.dumps(
                    [
                        self.target.kind,
                        cfg.constant,
                        self.target.source,
                        asdict(evals),
                    ],
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest(),
            "original_text": original,
            "best_text": original,
            "best_score": None,
            "rounds_done": 0,
            "rejected": [],
            "history": [],
            "total_cost": 0.0,
            # What the run made in ``out_dir``: its log and its round directories, by name.
            "made": [],
            # What each of them carries to say so (:func:`_made_by`): a run that goes on
            # from another's state takes its mark, as it takes on its log and rounds.
            "run": secrets.token_hex(16),
        }
        saved = self._earlier_state()
        if saved is not None:
            if not cfg.fresh and all(saved.get(key) == self.state[key] for key in _RESUME_KEYS):
                # A state of before the record, or the marks, were kept: nothing is its own.
                saved.setdefault("made", [])
                saved.setdefault("run", self.state["run"])
                self.state = saved
                self._open_log(self.state["made"])
                return
            self.state["run"] = saved.get("run", self.state["run"])
            # Another run's rounds are not this run's: its work directories would be graded again.
            self._discard_earlier_run(saved)
        # The earlier run's log goes on, unless this run starts fresh.
        self._open_log([] if saved is None or cfg.fresh else saved.get("made", []))
        if saved is not None and not cfg.fresh:
            self._log("state.json belongs to another target or eval set; starting over")

    def _earlier_state(self) -> dict[str, Any] | None:
        """Return the state an earlier run saved in ``out_dir``, or ``None`` when there is none.

        Raises:
            ValueError: When ``state.json`` is not a run's state: the directory is
                someone else's, and is neither resumed nor cleared.
        """
        try:
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        if not isinstance(saved, dict) or not saved.keys() >= set(_STATE_KEYS):
            raise ValueError(
                f"{self.state_path} is not the state of a SkillOpt run; "
                "delete it or name another out_dir"
            )
        return saved

    def _discard_earlier_run(self, saved: dict[str, Any]) -> None:
        """Remove what the run that saved *saved* left on disk, by its own record.

        The round directories it made (``made``; the one it was in
        included); for a ``fresh`` run also its state, its log and the
        proposal it published for this target.  Nothing is the run's by
        its name alone: a ``round_01`` or a ``log.txt`` the record does
        not list (someone else's, or of a version that kept no record)
        stays, as does what was put in the place of what it made, and so
        does a proposal that is not the very file that run wrote (another
        run's for the same target, the same text included).  A round
        directory in which a rollout of that run still works
        (:func:`_in_use`) stays too, on this run's record: a later run
        removes it.
        """
        for name in saved.get("made", []):
            path = self.cfg.out_dir / str(name)
            if not _made_by(path, self.state["run"]):
                continue
            if _ROUND_DIR.fullmatch(str(name)):
                if _in_use(path):
                    self.state["made"].append(name)
                else:
                    shutil.rmtree(path, ignore_errors=True)
            elif self.cfg.fresh and _LOG_FILE.fullmatch(str(name)):
                path.unlink(missing_ok=True)
        if not self.cfg.fresh:
            return
        self.state_path.unlink()
        proposal = self.target.proposal_path()
        if saved.get("published") and saved["published"] == _file_id(proposal):
            if proposal.read_text(encoding="utf-8") == self.target.render(saved["best_text"]):
                proposal.unlink()

    def _open_log(self, earlier: list[Any]) -> None:
        """Set ``log_path`` to the run's log: the one *earlier* lists, else a file made now.

        *earlier* is the record (``made``) of the state the run goes on
        from.  A log that record does not list is not the run's,
        whatever its name: the run makes one of its own, ``log.txt`` or
        ``log_N.txt`` when that name is taken, and records it once the
        file is there (made exclusively: never a file someone else put
        there meanwhile).
        """
        out_dir, run = self.cfg.out_dir, self.state["run"]
        logs = (str(n) for n in earlier if _LOG_FILE.fullmatch(str(n)))
        name = next((n for n in logs if _made_by(out_dir / n, run)), "")
        tries = 1
        while not name:
            name = "log.txt" if tries == 1 else f"log_{tries}.txt"
            try:
                with (out_dir / name).open("x", encoding="utf-8") as fh:
                    fh.write(_run_mark(run))
            except FileExistsError:
                name, tries = "", tries + 1
        self.log_path = self.cfg.out_dir / name
        if name not in self.state["made"]:
            self.state["made"].append(name)
            self._save()

    def _round_dir(self, k: int) -> Path:
        """Make the directory for the artifacts of round *k* (0-based), and return it.

        ``round_NN``, or ``round_NN_tryM`` when that name is taken: by
        an attempt at the round that did not end, whose work directories
        hold files a check of this attempt would pass on, or by someone
        else.  The directory is this run's because the run made it; the
        state says so (``made``) before anything is written into it.
        """
        name = f"round_{k + 1:02d}"
        tries = 1
        while True:
            try:
                (self.cfg.out_dir / name).mkdir()
                break
            except FileExistsError:
                tries += 1
                name = f"round_{k + 1:02d}_try{tries}"
        round_dir = self.cfg.out_dir / name
        (round_dir / _RUN_MARK).write_text(_run_mark(self.state["run"]), encoding="utf-8")
        self.state["made"].append(name)
        self._save()
        return round_dir

    # -- helpers ---------------------------------------------------------

    def _log(self, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        logger.info("skillopt: %s", message)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _save(self) -> None:
        # Whole or not at all: ``status`` reads the file while a run writes it.
        # In place of a link at its name, never through it, as the proposal is.
        atomic_write_text(
            self.state_path,
            json.dumps(self.state, indent=1),
            create_mode=0o666,
            follow_symlink=False,
        )

    def _spend(
        self,
        cost: float,
        tokens: int,
        steps: int,
        model: str = "",
        binding: tuple[Any, str] | None = None,
        parts: tuple[tuple[str, float, int], ...] = (),
    ) -> None:
        self.state["total_cost"] = float(self.state["total_cost"]) + cost
        _attribute(self.parent, cost, tokens, steps, model, binding, parts)

    def _rollouts(self, target: Target, tasks: list[EvalTask], work_root: Path) -> list[Rollout]:
        """Roll *target* out on *tasks* through the env; results in task order.

        No batch starts after a Stop.  The in-process env sees a Stop
        itself and ends its batch within :data:`STOP_GRACE_SECONDS`, so
        an exception that Stop injects into this thread waits for the
        batch's end (``tool_interrupt.call_without_injection``): what
        the batch spent is on the books before the Stop is raised here.
        Another env, a subclass with ``rollouts`` of its own included,
        is ended by the injected exception, as any code is.

        Raises:
            KeyboardInterrupt: When the task was stopped.
            ToolCallInterrupted: When the tool call the run is in was stopped.
        """
        self._raise_if_stopped()
        if type(self.env).rollouts is InProcessEnv.rollouts:
            results = tool_interrupt.call_without_injection(self._batch, target, tasks, work_root)
        else:
            results = self._batch(target, tasks, work_root)
        self._raise_if_stopped()
        return results

    @staticmethod
    def _raise_if_stopped() -> None:
        """Raise the Stop of the tool call the run is in, or of its task, once one was pressed."""
        tool_interrupt.raise_if_interrupted()
        if stop_signal.stop_requested():
            raise KeyboardInterrupt

    def _batch(self, target: Target, tasks: list[EvalTask], work_root: Path) -> list[Rollout]:
        """Run one batch of rollouts, charge and log each, and write ``rollouts.json``."""
        work_root.mkdir(parents=True, exist_ok=True)
        results = self.env.rollouts(target, tasks, self.cfg, work_root)
        for r in results:
            self._spend(r.cost, r.tokens, r.steps)
            self._log(
                f"  {r.task_id}: {'PASS' if r.passed else 'FAIL'} ({r.verdict}) "
                f"steps={r.steps} ${r.cost:.4f}"
            )
        (work_root / "rollouts.json").write_text(
            json.dumps([asdict(r) for r in results], indent=1),
            encoding="utf-8",
        )
        return results

    def _ask(self, prompt: str, name: str) -> str:
        """One non-agentic call to the optimizer model; ``""`` when the call fails or is refused."""
        agent = KISSAgent(f"skillopt {name}")
        model = self.cfg.optimizer_model or self.cfg.model
        binding = None
        if self.parent is not None:
            from kiss.agents.sorcar.sorcar_agent import side_call_binding

            binding = side_call_binding(self.parent)
        try:
            return agent.run(
                model_name=model,
                prompt_template=prompt,
                is_agentic=False,
                verbose=False,
                model_config=self.cfg.model_config,
            )
        except Exception as exc:  # noqa: BLE001 - a refused analyst must not end the run
            self._log(f"  {name} call failed: {type(exc).__name__}: {exc}")
            return ""
        finally:
            # ONE charge of the call's whole spend, each model's part filed
            # under its model: a refused call is made once more on the
            # refusal fallback model of the settings.
            parts = agent.spend_by_model(model)
            self._spend(
                sum(cost for _, cost, _ in parts), sum(used for _, _, used in parts), 1,
                model, binding, parts,
            )

    def _analyze(self, rollouts: list[Rollout], template: str, name: str) -> list[Patch]:
        """Run one analyst over minibatches of *rollouts* and collect its patches."""
        patches: list[Patch] = []
        for batch in _chunks(rollouts, self.cfg.minibatch):
            prompt = substitute_prompt_args(
                template,
                {
                    "text": self.state["best_text"],
                    "trajectories": _format_trajectories(
                        batch, self.tasks_by_id, self.cfg.trajectory_total_chars
                    ),
                    "format": substitute_prompt_args(
                        PATCH_FORMAT, {"max_patches": str(self.cfg.edit_budget)}
                    ),
                },
            )
            patches.extend(parse_patches(self._ask(prompt, name)))
        self._log(f"  {name}: {len(patches)} patches from {len(rollouts)} trajectories")
        return patches

    def _rank(
        self, patches: list[Patch], budget: int, score: float, rollouts: list[Rollout]
    ) -> list[Patch]:
        """Merge and rank *patches* down to *budget* with one model call.

        *rollouts* (the current text's rollouts) are summarized as per-task
        verdicts: they ground the request in the actual tasks, without which
        claude-fable-5-1 refuses a bare "rank these instruction patches" prompt.
        """
        verdicts = "\n".join(
            f"- {r.task_id}: {self.tasks_by_id[r.task_id].prompt!r} -> {r.verdict}"
            for r in rollouts
        )
        rejected = [
            {"score_when_tried": r["score"], "patches": r["patches"]}
            for r in self.state["rejected"]
        ]
        prompt = substitute_prompt_args(
            RANKER_PROMPT,
            {
                "budget": str(budget),
                "text": self.state["best_text"],
                "score": f"{score:.3f}",
                "verdicts": verdicts or "(none)",
                "patches": _format_patches(patches),
                "rejected": json.dumps(rejected, indent=1) if rejected else "(none)",
                "format": substitute_prompt_args(PATCH_FORMAT, {"max_patches": str(budget)}),
            },
        )
        reply = self._ask(prompt, "ranker")
        if not reply:
            # The ranker call failed: fall back to the analysts' order, one patch per anchor.
            unique = _distinct(patches)[:budget]
            self._log(f"  ranker unavailable; applying the first {len(unique)} distinct patches")
            return unique
        return parse_patches(reply)[:budget]

    @staticmethod
    def _score(rollouts: list[Rollout]) -> float:
        return sum(r.passed for r in rollouts) / len(rollouts) if rollouts else 0.0

    # -- the loop ----------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Run ``cfg.epochs`` epochs of rounds and return the final report dict."""
        rounds_per_epoch = math.ceil(len(self.train) / max(1, self.cfg.batch_size))
        total = self.cfg.epochs * rounds_per_epoch
        first = int(self.state["rounds_done"])
        self._log(
            f"target={self.target.path} kind={self.target.kind} tasks={len(self.tasks)} "
            f"train={len(self.train)} select={len(self.select)} rounds={total} "
            f"model={self.cfg.model} optimizer={self.cfg.optimizer_model or self.cfg.model}"
        )
        try:
            for k in range(first, first + total):
                if float(self.state["total_cost"]) >= self.cfg.max_cost:
                    self._log(
                        f"stopping: spent ${self.state['total_cost']:.2f} "
                        f">= max_cost ${self.cfg.max_cost:.2f}"
                    )
                    break
                offset = (k % rounds_per_epoch) * self.cfg.batch_size
                batch = self.train[offset : offset + self.cfg.batch_size]
                budget = edit_budget(k - first, total, self.cfg.edit_budget, self.cfg.edit_floor)
                self._log(f"round {k + 1}/{first + total}: edit budget {budget}")
                self._round(k, budget, batch)
                self.state["rounds_done"] = k + 1
                self._save()
        finally:
            # A round a Stop or a crash ended is not history, the next run plays it
            # again; what it spent stays counted.
            del self.state["history"][int(self.state["rounds_done"]) :]
            self._save()
        return self.report()

    def _round(self, k: int, budget: int, batch: list[EvalTask]) -> None:
        round_dir = self._round_dir(k)
        summary: dict[str, Any] = {
            "round": k + 1,
            "edit_budget": budget,
            "train_tasks": [t.id for t in batch],
            "best_score": None,
            "candidate_score": None,
            "accepted": False,
            "reason": "",
            "patches": [],
            "cost_before": float(self.state["total_cost"]),
        }
        self.state["history"].append(summary)

        best = self.target.materialize(self.state["best_text"], round_dir / "best")
        # A task with an imported trajectory is offline: the env may not be able
        # to run it at all (a trajectory imported from another benchmark's env), so
        # its imported trajectory stands in for its training rollout every round.
        train_rollouts = [self.imported[t.id] for t in batch if t.id in self.imported]
        if train_rollouts:
            self._log(f"using {len(train_rollouts)} imported trajectories for the training batch")
        todo = [t for t in batch if t.id not in self.imported]
        if todo:
            self._log("rolling out the current best on the training batch")
            train_rollouts += self._rollouts(best, todo, round_dir / "train")
        by_id = {r.task_id: r for r in train_rollouts}
        missing = [t for t in self.select if t.id not in by_id]
        if missing:
            self._log("rolling out the current best on the remaining selection tasks")
            for r in self._rollouts(best, missing, round_dir / "select_best"):
                by_id[r.task_id] = r
        best_rollouts = [by_id[t.id] for t in self.select]
        best_score = self._score(best_rollouts)
        summary["best_score"] = best_score
        summary["best_results"] = {r.task_id: r.passed for r in best_rollouts}
        self.state["best_score"] = best_score
        self._log(f"best pass rate on selection tasks: {best_score:.3f}")

        failed = [r for r in train_rollouts if not r.passed]
        passed = [r for r in train_rollouts if r.passed]
        patches: list[Patch] = []
        if failed:
            patches += self._analyze(failed, FAILURE_ANALYST_PROMPT, "failure analyst")
        if passed:
            patches += self._analyze(passed, SUCCESS_ANALYST_PROMPT, "success analyst")
        (round_dir / "proposed_patches.json").write_text(_format_patches(patches), encoding="utf-8")
        if not patches:
            summary["reason"] = "analysts proposed no patches"
            self._log(summary["reason"])
            return

        ranked = self._rank(patches, budget, best_score, best_rollouts)
        summary["patches"] = [asdict(p) for p in ranked]
        candidate_text = self.state["best_text"]
        for patch in ranked:
            applied = apply_patch(candidate_text, patch)
            if applied is None:
                self._log(f"  skipped patch with missing anchor: {patch.anchor[:60]!r}")
                continue
            candidate_text = applied
        if candidate_text == self.state["best_text"]:
            summary["reason"] = "ranked patches did not change the text"
            self._log(summary["reason"])
            return
        reason = self.target.validate(candidate_text)
        (round_dir / "candidate.txt").write_text(candidate_text, encoding="utf-8")
        if reason:
            summary["reason"] = f"rejected before rollout: {reason}"
            self.state["rejected"].append(
                {"round": k + 1, "score": None, "patches": summary["patches"]}
            )
            self._log(summary["reason"])
            return

        candidate = self.target.materialize(candidate_text, round_dir / "candidate")
        self._log("rolling out the candidate on the selection tasks")
        cand_rollouts = self._rollouts(candidate, self.select, round_dir / "select_candidate")
        cand_score = self._score(cand_rollouts)
        summary["candidate_score"] = cand_score
        summary["candidate_results"] = {r.task_id: r.passed for r in cand_rollouts}
        if cand_score > best_score:
            # Published first: a candidate whose proposal is not written is not the best.
            proposal = self.target.write_proposal(candidate_text)
            summary["accepted"] = True
            summary["reason"] = f"accepted: {cand_score:.3f} > {best_score:.3f}"
            self.state["best_text"] = candidate_text
            self.state["best_score"] = cand_score
            self.state["proposal"] = str(proposal)
            self.state["published"] = _file_id(proposal)
        else:
            summary["reason"] = f"rejected: {cand_score:.3f} <= {best_score:.3f}"
            self.state["rejected"].append(
                {"round": k + 1, "score": cand_score, "patches": summary["patches"]}
            )
        self._log(summary["reason"])

    # -- reporting -----------------------------------------------------------

    def report(self) -> dict[str, Any]:
        """Return the run's report: scores per round, the diff, and the proposal path."""
        return _report(self.state, self.cfg.out_dir)


def _report(state: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Return the report of the run whose state (``state.json`` in *out_dir*) is *state*."""
    original = state["original_text"]
    best = state["best_text"]
    return {
        "target": state["target"],
        "kind": state["kind"],
        "tasks": len(state["task_ids"]) if "task_ids" in state else "?",
        "rounds_done": state["rounds_done"],
        "best_score": state["best_score"],
        "improved": best != original,
        "proposal": state.get("proposal", ""),
        "total_cost": round(float(state["total_cost"]), 4),
        "rounds": state["history"],
        "diff": _diff(original, best),
        "out_dir": str(out_dir),
    }


def _diff(original: str, best: str) -> str:
    """Unified diff of two texts (line-based, no trailing-newline artifacts)."""
    return "\n".join(
        difflib.unified_diff(
            original.splitlines(),
            best.splitlines(),
            "original",
            "best",
            n=2,
            lineterm="",
        )
    )


def _rate(value: Any) -> str:
    """Format a pass rate, or ``n/a`` when it was never measured."""
    return f"{value:.3f}" if isinstance(value, (int, float)) else "n/a"


def format_report(report: dict[str, Any]) -> str:
    """Render :meth:`Optimizer.report` as text for the model or the terminal."""
    lines = [
        f"target: {report['target']} ({report['kind']})",
        f"tasks: {report['tasks']}  rounds done: {report['rounds_done']}  "
        f"best pass rate: {_rate(report['best_score'])}  total cost: ${report['total_cost']:.4f}",
        f"state and per-round artifacts: {report['out_dir']}",
    ]
    for r in report["rounds"]:
        lines.append(
            f"round {r['round']}: edit budget {r['edit_budget']}, best {_rate(r['best_score'])}, "
            f"candidate {_rate(r['candidate_score'])}, {r['reason']}"
        )
        for p in r["patches"]:
            lines.append(f"    {p['op']} @ {p['anchor'][:50]!r}: {p['text'][:120]!r}")
    if report["improved"]:
        lines.append(f"proposal written to: {report['proposal']}")
        lines.append("diff original -> best:\n" + report["diff"])
    else:
        lines.append(
            "no candidate beat the original; the target is unchanged and no proposal was written"
        )
    return "\n".join(lines)


def run_optimization(cfg: OptimizeConfig, parent: Any = None) -> dict[str, Any]:
    """Run the optimizer for *cfg* and return its report dict.

    One run at a time per ``cfg.out_dir``, in whatever process and under
    whatever name the directory is reached: the run holds the lock file
    ``<out_dir>.lock`` beside the resolved directory from before it reads
    the earlier state to after its last save.  Two runs there read one
    state and wrote the same round directories and checkpoints.  And one
    run at a time per target, whatever their ``out_dir``: two wrote, and
    a ``fresh`` one removed, the same ``<target>.proposed``.  That lock
    file is ``.<target>.proposed.lock``, beside the target.

    Raises:
        ValueError: When another run holds ``cfg.out_dir`` or the target.
    """
    out_dir = cfg.out_dir.resolve()
    proposal = load_target(cfg.target, cfg.constant).proposal_path()
    with exclusive_file_lock(out_dir.with_name(out_dir.name + ".lock"), blocking=False) as free:
        if not free:
            raise ValueError(f"another optimization is running in {cfg.out_dir}")
        lease = proposal.with_name(f".{proposal.name}.lock")
        with exclusive_file_lock(lease, blocking=False) as alone:
            if not alone:
                raise ValueError(f"another optimization of {cfg.target} is running")
            return Optimizer(cfg, parent).run()


# --------------------------------------------------------------------------
# the SEA class and its tools
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are SkillOpt, an optimizer for agent instruction texts. Targets: a skill (a SKILL.md
file), a Sorcar Extension Agent (a *_sea.py file whose system_prompt() returns a string
constant), or a named module-level string constant of any Python file (pass `constant`,
e.g. SYSTEM_PROMPT, for a SEA that formats its prompt inside a class). Your tools run the
optimization loop; you drive it and report the outcome.

Procedure:
1. From the request, identify the target file (and constant name, if any), the eval set
   JSON, the epoch count (default 1), the rollout model (default: your own) and the
   artifact dir (default: <scratch dir>/skillopt/<target stem>, in the Scratch dir of
   Task Settings). If the eval set path is missing, ask for it; do not write one unless
   asked. An eval set may name its own rollout env (`"env"`) and imported trajectories
   (`"train_rollouts"`) that stand in for its tasks' training rollouts.
2. Call `optimize` once with those arguments. It runs every round (rollouts, analysts,
   ranking, gate) and returns a report. Expect many minutes.
3. Report: pass rate before and after, which patches were accepted or rejected and why,
   the diff, the proposal path, and total cost. Quote the report's numbers; never invent
   results. Rollout artifacts (trajectories, patches, candidates) are under the out_dir.

Rules:
- Never edit the target file. Accepted text goes to <target>.proposed for the user.
- Do not run the eval tasks or the target yourself with Bash; `optimize` does that.
- Use `status` to summarize an earlier run's state without spending anything.
"""
"""The operating manual for the orchestrating model."""


def optimize(
    target: str,
    evals: str,
    out_dir: str = "",
    epochs: int = 1,
    model: str = "",
    optimizer_model: str = "",
    edit_budget: int = 4,
    max_workers: int = 4,
    rollout_budget: float = 1.0,
    max_cost: float = 20.0,
    fresh: bool = False,
    constant: str = "",
) -> str:
    """Optimize a skill or SEA prompt against an eval set and return the report.

    Args:
        target: Path of the SKILL.md or *_sea.py to optimize (never modified).
        evals: Path of the eval set JSON (see the module docstring for the format).
        constant: Name of a module-level string constant of *target* to optimize
            instead of its ``system_prompt()`` text (for a SEA that builds its
            prompt inside a class or function).
        out_dir: Directory for state, logs, trajectories and candidates
            (default: ``<target dir>/.skillopt/<target stem>``).
        epochs: Passes over the training tasks (one round per batch of 40 tasks).
        model: Model that runs the rollouts (default: the calling agent's model).
        optimizer_model: Model for the analysts and the ranker (default: *model*).
        edit_budget: Maximum patches applied in the first round (decays to 2).
        max_workers: Parallel rollouts.
        rollout_budget: USD cap per rollout.
        max_cost: USD cap for the whole run; rounds stop once reached.
        fresh: Ignore earlier state in *out_dir* and restart from the target's text.

    Returns:
        The textual report of every round, the diff and the proposal path.
    """
    parent = _calling_agent()
    target_path = Path(target).expanduser()
    if not model:
        model = str(getattr(parent, "model_name", "") or "")
    if not model:
        from kiss.core.models.model_info import get_default_model

        model = get_default_model()
    cfg = OptimizeConfig(
        target=target_path,
        evals=Path(evals).expanduser(),
        out_dir=Path(out_dir).expanduser()
        if out_dir
        else target_path.parent / ".skillopt" / target_path.stem,
        model=model,
        optimizer_model=optimizer_model,
        epochs=max(1, epochs),
        edit_budget=max(1, edit_budget),
        max_workers=max(1, max_workers),
        rollout_budget=rollout_budget,
        max_cost=max_cost,
        fresh=fresh,
        constant=constant,
    )
    return format_report(run_optimization(cfg, parent))


def status(out_dir: str) -> str:
    """Summarize the state of an earlier optimization run without running anything.

    Args:
        out_dir: The ``out_dir`` an earlier ``optimize`` call used.

    Returns:
        The same textual report ``optimize`` returns, built from ``state.json``.
    """
    try:
        text = (Path(out_dir).expanduser() / "state.json").read_text(encoding="utf-8")
    except FileNotFoundError:  # also one a ``fresh`` run removed a moment ago
        return f"no state.json under {out_dir}"
    return format_report(_report(json.loads(text), Path(out_dir).expanduser()))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the optimizer from the command line; return the exit code."""
    parser = argparse.ArgumentParser(description="SkillOpt for skills and SEAs")
    parser.add_argument("--target", required=True)
    parser.add_argument("--evals", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--optimizer-model", default="")
    parser.add_argument("--model-config", default="", help="JSON dict passed to the model")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--edit-budget", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--rollout-budget", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-cost", type=float, default=20.0)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--constant", default="", help="module-level string constant of --target to optimize"
    )
    parser.add_argument("--trajectory-total-chars", type=int, default=20000)
    args = parser.parse_args(argv)
    cfg = OptimizeConfig(
        target=Path(args.target),
        evals=Path(args.evals),
        out_dir=Path(args.out_dir),
        model=args.model,
        optimizer_model=args.optimizer_model,
        model_config=json.loads(args.model_config) if args.model_config else None,
        epochs=args.epochs,
        edit_budget=args.edit_budget,
        max_workers=args.max_workers,
        rollout_budget=args.rollout_budget,
        max_steps=args.max_steps,
        max_cost=args.max_cost,
        fresh=args.fresh,
        trajectory_total_chars=args.trajectory_total_chars,
        constant=args.constant,
    )
    print(format_report(run_optimization(cfg)))
    return 0


if __name__ == "__main__":
    # ``python -m`` loads this file as ``__main__``; an env module importing
    # ``kiss.agents.seas.skillopt.skillopt_sea`` would otherwise get a second copy of
    # ``Env`` and fail the ``isinstance`` check in ``make_env``.
    from kiss.agents.seas.skillopt.skillopt_sea import main as _main

    raise SystemExit(_main())
