# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The child process of ``test_base_sea_root_layer.py``: one case under an edited ``BaseSea``.

``python -m kiss.tests.server.base_sea_root_layer_child <case>``, started
in a scratch directory of the test's own, rebinds methods of
:class:`BaseSea` in THIS process before anything runs, as an edit of
``base_sea.py`` followed by a daemon restart does, runs the named case on
the real pipeline and prints what it observed as one JSON line, the last
of its output.  The test asserts on that line, so its own process never
changes the class every run of that process goes through.  The product
has no setting that names another base file: the root layer is the class
this module imports, whatever process it is.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import sys
import unittest
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from kiss.agents.seas.base.base_sea import ALLOW, BaseSea, Verdict, refuse
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.merge_conflict_resolver import run_merge_sea
from kiss.agents.sorcar.persistence import _add_task
from kiss.agents.sorcar.run_config import PROVENANCE_EXPLICIT
from kiss.agents.sorcar.sea_apply import RUN_CONFIG_FIELD, apply_sea
from kiss.agents.sorcar.sea_commands import evaluate_sea, sea_layers
from kiss.server import sorcar
from kiss.server.task_update import run_task_update_sea
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve, tool_call_body
from kiss.tests.persistence_helpers import redirect_db, restore_db
from kiss.tests.server.conftest import run_git_checked
from kiss.tests.server.test_append_basic_tools import DaemonRunApiHarness

HOUSE_RULE = "\n\nHOUSE RULE: answer in British English."

SEA_WITH_RULE = """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def system_prompt(self, system_prompt):
        return system_prompt + "\\n\\nSEA RULE"

    def prompt(self, task):
        return f"[sea] {task}"
"""


def house_tool(text: str) -> str:
    """Return *text* unchanged (the tool the edited base adds)."""
    return text


def _house_system_prompt(self: BaseSea, system_prompt: str) -> str:
    return system_prompt + HOUSE_RULE


def _house_tools(self: BaseSea, tools: list[Any]) -> list[Any]:
    return tools + [house_tool]


def _house_tool_call_hook(self: BaseSea, name: str, args: dict[str, Any]) -> Verdict:
    if name == "task_context" or (name == "Bash" and "rm -rf" in str(args.get("command", ""))):
        return refuse("Blocked by base")
    return ALLOW


def _house_llm_call_hook(self: BaseSea, new_messages: list[Any]) -> list[Any]:
    return list(reversed(new_messages))


def _memory_settings(self: BaseSea, settings: dict[str, Any]) -> dict[str, Any]:
    return settings | {"use_memory": True}


def _brief_prompt(self: BaseSea, task: str) -> str:
    return f"{task} (be brief)"


_HOUSE_EDIT: dict[str, Callable[..., Any]] = {
    "system_prompt": _house_system_prompt,
    "tools": _house_tools,
    "tool_call_hook": _house_tool_call_hook,
    "llm_call_hook": _house_llm_call_hook,
}
"""The edit of ``base_sea.py`` most cases run under: a rule, a tool, a refusal, a reordering."""


class PlainRunHarness(DaemonRunApiHarness):
    """A real daemon whose plain run (it names no SEA) is the real agent on the stand-in model."""

    def plain_run(self, script: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        """Run a plain task whose model makes the *script* calls; return its three requests."""
        self.recording_model.script = script
        result = sorcar.run(
            "plain task",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
        )
        assert result.success is True, result.text
        requests = self.recording_model.executor_requests
        assert len(requests) == 3, requests
        return requests


class _RefusedThenAllowedRun(PlainRunHarness):
    """The run of :func:`plain_daemon_run`: a call the edited base refuses, then one it allows."""

    requests: list[dict[str, Any]]

    def runTest(self) -> None:  # noqa: N802 — unittest's name for the one test of a case
        """Keep the run's requests for :func:`plain_daemon_run` to return."""
        self.requests = self.plain_run([
            ("Bash", {"command": "echo rm -rf e1-blocked", "description": "blocked"}),
            ("Bash", {"command": "echo e1-allowed", "description": "allowed"}),
        ])


def plain_daemon_run() -> list[dict[str, Any]]:
    """Run a plain task through a real daemon of this process; return the model's requests."""
    case = _RefusedThenAllowedRun()
    outcome = unittest.TestResult()
    case.run(outcome)
    problems = outcome.errors + outcome.failures
    assert not problems, "\n".join(text for _, text in problems)
    return case.requests


def _tool_labels(tools: list[Any]) -> list[str]:
    """Return ``"house_tool"`` for the edited base's own tool object, else the ``repr`` of a tool.

    A function cannot cross the process boundary, so the test compares
    labels: only the very object the base added gets the bare name.
    """
    return ["house_tool" if tool is house_tool else repr(tool) for tool in tools]


def plain_command() -> dict[str, Any]:
    """Apply the layers of a command that names no SEA; return what its hooks do."""
    cmd: dict[str, Any] = {"prompt": "p"}
    overridden = apply_sea(cmd)
    return {
        "overridden": sorted(overridden),
        "system_prompt": cmd["systemPromptHook"]("X"),
        "tools": _tool_labels(cmd["toolsHook"]([])),
        "llm_call": cmd["llmCallHook"]([1, 2]),
        "verdict": dataclasses.asdict(cmd["toolCallHook"]("Bash", {"command": "rm -rf x"})),
    }


def sea_on_the_base() -> dict[str, Any]:
    """Apply a command that names a SEA file deriving from the edited base; return what it got.

    The SEA file is written to the working directory.
    """
    sea = Path.cwd() / "rule_sea.py"
    sea.write_text(SEA_WITH_RULE)
    cmd: dict[str, Any] = {"seaPath": str(sea), "prompt": "do it"}
    overridden = apply_sea(cmd)
    layers = sea_layers(sea)
    return {
        "overridden": sorted(overridden),
        "prompt": cmd["prompt"],
        "system_prompt": cmd["systemPromptHook"]("X"),
        "tools": _tool_labels(cmd["toolsHook"]([])),
        "sea": cmd[RUN_CONFIG_FIELD]["sea"],
        "defines_system_prompt": sea_commands.defines(layers, "system_prompt"),
        "defines_tools": sea_commands.defines(layers, "tools"),
    }


def pinned_setting() -> dict[str, Any]:
    """Apply two plain commands with ``useMemory: False``, one persisted and one explicit.

    Returns:
        Per command: the fields the base overrode, the resulting
        ``useMemory``, and for the persisted one its ``pinned`` record.
    """
    persisted: dict[str, Any] = {"prompt": "p", "useMemory": False}
    persisted_overridden = apply_sea(persisted)
    explicit: dict[str, Any] = {
        "prompt": "p", "useMemory": False,
        "provenance": {"use_memory": PROVENANCE_EXPLICIT},
    }
    explicit_overridden = apply_sea(explicit)
    return {
        "persisted": {
            "overridden": sorted(persisted_overridden),
            "useMemory": persisted["useMemory"],
            "pinned": persisted[RUN_CONFIG_FIELD]["pinned"],
        },
        "explicit": {
            "overridden": sorted(explicit_overridden),
            "useMemory": explicit["useMemory"],
        },
    }


def rewritten_prompt() -> dict[str, Any]:
    """Apply a plain command and evaluate the bare base on a task with a ``{task_id}``."""
    cmd: dict[str, Any] = {"prompt": "p"}
    overridden = apply_sea(cmd)
    return {
        "overridden": sorted(overridden),
        "prompt": cmd["prompt"],
        "evaluated": evaluate_sea([BaseSea()], "t {task_id}", task_id="T-1").prompt,
    }


@contextlib.contextmanager
def _private_history() -> Iterator[None]:
    """Point persistence at a history database in the working directory for the block."""
    saved = redirect_db(Path.cwd() / "kiss-home")
    try:
        yield
    finally:
        restore_db(saved)


def _work_dir() -> Path:
    """Make ``work`` in the working directory, beside the history database's folder; return it."""
    work = Path.cwd() / "work"
    work.mkdir()
    return work


def task_update_side_channel() -> dict[str, Any]:
    """Run the task-update child of a parent task on a scripted model that asks for the context.

    Returns:
        The update's ``text`` and the model's ``requests``.
    """
    work = _work_dir()
    with _private_history():
        parent = ChatSorcarAgent("task-update-parent")
        parent.work_dir = str(work)
        task_id, chat_id = _add_task(
            "Parent task prompt", chat_id="", extra={"model": MODEL, "work_dir": str(work)},
        )
        parent.resume_chat_by_id(chat_id)
        with parent._task_id_lock:
            parent._last_task_id = task_id
        script = [
            tool_call_body("task_context", {"task_id": task_id}, prompt_tokens=500),
            finish_body("<p>report</p>", prompt_tokens=800),
        ]
        with serve(script) as (url, requests):
            parent.model_name = MODEL
            parent.model_config = {"base_url": url, "api_key": "local"}
            text, _cost = run_task_update_sea(parent, task_id)
    return {"text": text, "requests": requests}


def merge_side_channel() -> list[dict[str, Any]]:
    """Run the merge-conflict resolver on a scripted model that calls ``Bash`` and ``house_tool``.

    Returns:
        The model's requests.
    """
    work = _work_dir()
    run_git_checked(work, "init", "-q")
    with _private_history():
        parent = ChatSorcarAgent("merge-parent")
        parent.work_dir = str(work)
        script = [
            tool_call_body("Bash", {"command": "rm -rf build"}, prompt_tokens=500),
            tool_call_body("house_tool", {"text": "echo"}, prompt_tokens=600),
            finish_body("<p>merged</p>", prompt_tokens=800),
        ]
        with serve(script) as (url, requests):
            parent.model_name = MODEL
            parent.model_config = {"base_url": url, "api_key": "local"}
            run_merge_sea(parent, "resolve f.txt", work)
    return requests


_CASES: dict[str, tuple[dict[str, Callable[..., Any]], Callable[[], Any]]] = {
    "plain_daemon_run": (_HOUSE_EDIT, plain_daemon_run),
    "plain_command": (_HOUSE_EDIT, plain_command),
    "sea_on_the_base": (_HOUSE_EDIT, sea_on_the_base),
    "pinned_setting": ({"settings": _memory_settings}, pinned_setting),
    "rewritten_prompt": ({"prompt": _brief_prompt}, rewritten_prompt),
    "task_update_side_channel": (_HOUSE_EDIT, task_update_side_channel),
    "merge_side_channel": (_HOUSE_EDIT, merge_side_channel),
}
"""Per case name: the methods its process's ``BaseSea`` is edited to, and the function to run."""


def main(case: str) -> None:
    """Edit this process's ``BaseSea`` for *case*, run it and print its result as a JSON line.

    Args:
        case: A key of ``_CASES``.
    """
    edit, run = _CASES[case]
    for name, method in edit.items():
        setattr(BaseSea, name, method)
    print(json.dumps(run()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
