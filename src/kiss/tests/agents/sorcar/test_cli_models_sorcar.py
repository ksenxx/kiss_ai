# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Sorcar-level end-to-end tests for the CLI-backed models.

Cover the wiring RelentlessAgent adds around
:class:`~kiss.core.kiss_agent.KISSAgent` for ``cc/*`` / ``codex/*`` models:
the task's ``work_dir`` reaches the CLI subprocess as its cwd (via the
framework-only ``model_config["work_dir"]`` key) and is named in the
task's instructions, the CLI gets Sorcar's system prompt and tools as its
system prompt, and the model's ``finish`` tool call (the text-based
protocol) ends the run.

How the CLI is started is checked on every host, with a stand-in
``claude`` that records its invocation and answers nothing: no model
output is made up.  What the real model does with that prompt is checked
by the ``live_cli`` test, which needs the ``claude`` CLI logged in (or
``ANTHROPIC_API_KEY``): run it with ``pytest -m live_cli``.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.tests.conftest import install_cli_script, posix_only

requires_claude = pytest.mark.skipif(
    shutil.which("claude") is None, reason="claude CLI not installed"
)

# A word of the model's own finish text, looked for in the summary the run returns.
_SUMMARY_MARKER = "summary-reached-7391"

# The task names no directory: the model learns it from the "Work dir" line
# of the instructions Sorcar adds to the task.
_TASK = (
    "Create the file proof.txt directly in your work dir with the write_file "
    "tool (give its absolute path), containing exactly the text live-ok. "
    f"Then call finish with success=True and a summary that contains the word {_SUMMARY_MARKER}."
)

# Records how it was started, then fails as a CLI that cannot answer would.
_RECORDING_CLI = """#!/usr/bin/env python3
import json, os, pathlib, sys
system = pathlib.Path(sys.argv[sys.argv.index("--system-prompt-file") + 1]).read_text()
with open({record!r}, "a") as record:
    record.write(json.dumps({{"argv": sys.argv[1:], "prompt": sys.stdin.read(),
                             "cwd": os.getcwd(), "system": system}}) + "\\n")
sys.exit("stand-in CLI: no reply scripted for this test")
"""


def write_file(path: str, text: str) -> str:
    """Write *text* to the file at *path*.

    Args:
        path: Absolute path of the file to create.
        text: The file's content.

    Returns:
        A confirmation naming the file, or why nothing was written.
    """
    if not os.path.isabs(path):
        return f"error: {path} is not an absolute path"
    Path(path).write_text(text)
    return f"wrote {path}"


def _run_task(work_dir: Path, model_name: str) -> dict[str, Any]:
    """Run the file-writing task on *model_name* in *work_dir*.

    Args:
        work_dir: The task's work dir, the only place it is named.
        model_name: The ``cc/*`` model to run.

    Returns:
        The parsed finish-YAML payload of the run.
    """
    agent = RelentlessAgent("sorcar cli work dir")
    result = agent.run(
        model_name=model_name,
        prompt_template=_TASK,
        work_dir=str(work_dir),
        max_sub_sessions=1,
        max_steps=6,
        verbose=False,
        tools=[write_file],
    )
    payload = yaml.safe_load(result)
    assert isinstance(payload, dict), result
    return payload


@posix_only("shebang claude shim on PATH cannot shadow the real CLI on Windows")
def test_relentless_passes_work_dir_as_cli_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI child runs in the task's work_dir with Sorcar's prompt and
    tools as its system prompt, and a CLI that answers nothing fails the run."""
    bin_dir, record = tmp_path / "bin", tmp_path / "invocations.jsonl"
    bin_dir.mkdir()
    cli = install_cli_script(bin_dir / "claude", _RECORDING_CLI.format(record=str(record)))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    # Fail closed: a noexec temp filesystem would let the real claude run instead.
    assert shutil.which("claude") == str(cli)
    work_dir = tmp_path / "task-work"
    work_dir.mkdir()
    payload = _run_task(work_dir, "cc/sonnet")
    calls = [json.loads(line) for line in record.read_text().splitlines()]
    assert len(calls) == 1
    assert Path(calls[0]["cwd"]).resolve() == work_dir.resolve()
    argv = calls[0]["argv"]
    assert argv[argv.index("--tools") + 1] == ""
    for told in ("finish", "tool_calls", "write_file"):
        assert told in calls[0]["system"], told
    for told in (_TASK, f"- Work dir: {work_dir}"):
        assert told in calls[0]["prompt"], told
    assert payload["success"] is False
    assert "no reply scripted" in payload["summary"]


@requires_claude
@pytest.mark.live_cli
@pytest.mark.slow
@pytest.mark.usefixtures("claude_live_billing")
def test_a_live_claude_task_writes_into_its_work_dir(tmp_path: Path) -> None:
    """The real claude CLI, given Sorcar's prompt, acts in the task's work dir and finishes.

    The directory is passed to the agent alone: the file the task asks
    for lands there only when Sorcar's instructions reached the model and
    the model called the tool, then ``finish``, through the text protocol;
    the word asked for in its summary is in the summary the run returns.
    """
    work_dir = tmp_path / "task-work"
    work_dir.mkdir()
    payload = _run_task(work_dir, "cc/haiku")
    assert payload["success"] is True and payload["is_continue"] is False, payload
    assert (work_dir / "proof.txt").read_text().strip() == "live-ok"
    assert _SUMMARY_MARKER in payload["summary"], payload
