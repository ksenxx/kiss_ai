# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end tests of the coding SEA (:mod:`kiss.agents.seas.coding.coding_sea`).

The tests build a :class:`~kiss.agents.seas.coding.coding_sea.ContainerHarness`
from a JSON config and drive the methods the generated trial SEA
delegates to it directly: the
trajectory log, the human-only tool answers, the destructive-command
guard, the finish gate, the test-context notes of the Edit tool and the
shell notes.  Tests that need a container start one with the Docker SDK
and skip when Docker is not available.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import os
import re
import threading
import time
import weakref
from pathlib import Path
from typing import Any

import docker
import pytest

from kiss.agents.seas.base.base_sea import BaseSea, LLMReply
from kiss.agents.seas.coding import coding_sea
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.container_jobs import JOBS_DIR
from kiss.agents.sorcar.docker_manager import DockerManager
from kiss.agents.sorcar.sea_settings import WORKER_DEFAULTS, resolve_settings
from kiss.core.kiss_error import BudgetExceededError
from kiss.core.tool_verdict import ALLOW, refuse
from kiss.tests.agents.seas.sea_contract import assert_no_removed_getters

MODEL = "gpt-5.6-luna"


def trajectory_records(path: Path) -> list[dict[str, Any]]:
    """Every record of the trajectory log *path*, one per LF-ended line; a bad line fails.

    Not ``str.splitlines``: it also breaks at U+2028, U+2029 and U+0085, text
    inside a record's strings (a model's answer, a command's output).  A blank
    line, or a last record without its LF, is a bad line too.
    """
    *lines, tail = path.read_text(encoding="utf-8").split("\n")
    assert tail == "", f"the last record of {path} has no LF: {tail!r}"
    return [json.loads(line) for line in lines]


def test_hooks_log_every_call_and_answer_interactive_tools(tmp_path: Path) -> None:
    """Every LLM call is counted; the tool hook logs calls and answers human-only tools."""
    # The hook ends the trial when its container is gone, so the test needs a
    # live one; without a Docker daemon the liveness check is skipped, while a
    # daemon without the image would report the stand-in "c" gone.
    live = _live_container("python:3.11-slim", "true")
    if live is None and _docker_client() is not None:
        pytest.skip("python:3.11-slim is not pulled")
    container_name = "c" if live is None else live.id
    try:
        config = tmp_path / "config.json"
        config.write_text(
            json.dumps(
                {
                    "container": container_name,
                    "workdir": "/app",
                    "prompt": "p",
                    "model": MODEL,
                    "trajectory": str(tmp_path / "trajectory.jsonl"),
                }
            )
        )
        harness = coding_sea.ContainerHarness(str(config))
        for expected in range(1, 4):
            assert harness.on_llm_call([{"role": "user", "content": "x"}]) == [
                {"role": "user", "content": "x"}
            ]
            assert harness.turns == expected
        # no turn cap: the calls around the old 200-turn limit go through like any other
        harness.turns = 199
        for expected in (200, 201, 202):
            assert harness.on_llm_call([{"role": "user", "content": "x"}]) == [
                {"role": "user", "content": "x"}
            ]
            assert harness.turns == expected
        # no wall-clock limit: tool results carry no time note
        tool_result = {"role": "tool", "content": "out"}
        assert harness.on_llm_call([tool_result]) == [{"role": "tool", "content": "out"}]
    finally:
        if live is not None:
            live.remove(force=True)
    if live is not None:
        # the container is gone: the next model call ends the trial
        with pytest.raises(BudgetExceededError):
            harness.on_llm_call([])
        # a run killed before that ``finally`` leaves it to end by itself; Docker then removes it
        assert live.attrs["Args"] == ["3600"] and live.attrs["HostConfig"]["AutoRemove"]
    assert harness.on_tool_call("Bash", {"command": "ls"}) == ALLOW
    assert harness.on_tool_call("ask_user_question", {"question": "?"}) != ALLOW
    assert harness.on_tool_call("talk", {"text": "hi", "language": "en"}) != ALLOW
    assert harness.on_tool_call("run_agent", {"agent": "slack", "task": "x"}) != ALLOW
    settings = resolve_settings(harness.settings())
    assert settings["docker_image"] == f"container:{container_name}"
    # The trial's toolset is its own ``finish`` (with the ``evidence``
    # argument the gate's review reads), the built-ins without ``decide`` (a
    # text classifier, not an oracle for the task's domain) and the checkpoint
    # tools; neither the module nor the harness carries a removed name.
    assert_no_removed_getters(coding_sea)
    assert not hasattr(harness, "if_append_basic_tools")

    def decide(state: str, questions: str) -> str:
        return ""

    def Bash(command: str) -> str:  # noqa: N802
        return ""

    def checkpoint(name: str) -> str:  # the host built-in of the same name
        return ""

    trial_tools = harness.tools([Bash, decide, checkpoint])
    assert [t.__name__ for t in trial_tools] == ["finish", "Bash", "checkpoint", "rollback"]
    assert trial_tools[0] is coding_sea.finish
    # the trial's container checkpoint replaces the host one
    assert trial_tools[2] == harness.checkpoint
    # The bundled ``coding`` SEA itself is a hidden worker: it is a factory
    # of trial SEAs, never a slash command of its own.
    assert coding_sea.CodingSea().settings({"model": "m"}) == {"model": "m", "hidden": True}
    assert sea_commands.get_command("coding") is None
    assert sea_commands.sea_settings(Path(coding_sea.__file__).resolve()) == {
        **WORKER_DEFAULTS, "hidden": True,
    }
    assert "/app" in harness.system_prompt() and "wall-clock" not in harness.system_prompt()
    events = trajectory_records(tmp_path / "trajectory.jsonl")
    assert [e["event"] for e in events].count("llm_call") == 7 + (live is not None)
    turns = [e["turn"] for e in events if e["event"] == "llm_call"]
    assert turns[:7] == [1, 2, 3, 200, 201, 202, 203]
    tool_events = [e for e in events if e["event"] == "tool_call"]
    assert [e["blocked"] for e in tool_events] == [False, True, True, True]



def test_append_to_last_tool_result_handles_every_message_shape() -> None:
    """The note lands in tool results of every provider shape.

    It is never appended to prompts or assistant turns.
    """
    anthropic: dict[str, Any] = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t", "content": "out"}],
    }
    anthropic_list: dict[str, Any] = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "t",
                "content": [{"type": "text", "text": "out"}],
            }
        ],
    }
    responses: dict[str, Any] = {"type": "function_call_output", "call_id": "c", "output": "out"}
    chat: dict[str, Any] = {"role": "tool", "tool_call_id": "c", "content": "out"}
    for message in (anthropic, anthropic_list, responses, chat):
        assert coding_sea.append_to_last_tool_result(message, "[note]")
    assert anthropic["content"][0]["content"] == "out\n\n[note]"
    assert anthropic_list["content"][0]["content"][-1]["text"] == "[note]"
    assert responses["output"] == "out\n\n[note]"
    assert chat["content"] == "out\n\n[note]"
    prompt: dict[str, Any] = {"role": "user", "content": "task"}
    assistant: dict[str, Any] = {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}
    for other in (prompt, assistant, "not a dict"):
        assert not coding_sea.append_to_last_tool_result(other, "[note]")
    assert prompt == {"role": "user", "content": "task"}
    assert assistant["content"] == [{"type": "text", "text": "hi"}]


def test_changed_definitions_and_test_paths() -> None:
    """The edit locator names the enclosing definitions of a change.

    The test-path heuristic covers common layouts; Python, Go receiver methods
    and exported JS functions are recognised.
    """
    from kiss.agents.seas.coding import coding_test_context as test_context

    changed = test_context.changed_definitions
    old = (
        "class Field:\n    def check(self):\n        return 1\n\n"
        "    def other(self):\n        pass\n"
    )
    new = (
        "class Field:\n    def check(self):\n        if True:\n            return 2\n\n"
        "    def other(self):\n        pass\n"
    )
    assert changed(old, new) == ["check", "Field"]
    # a deleted line points at the definition that lost it; a new top-level function names itself
    assert changed(new, old) == ["check", "Field"]
    assert changed("x = 1\n", "x = 1\ndef helper():\n    return 3\n") == ["helper"]
    # generic names are dropped, a change outside any definition yields nothing
    assert changed("def main():\n    a\n", "def main():\n    b\n") == []
    assert changed("a = 1\n", "a = 2\n") == []
    # Go receiver methods and exported JS functions are recognised too
    go_old = "func (s *Server) Start() {\n\treturn\n}\n"
    assert changed(go_old, go_old.replace("return", "run()")) == ["Start"]
    js_old = "export async function load() {\n  a\n}\n"
    assert changed(js_old, js_old.replace("  a\n", "  b\n")) == ["load"]
    # The note is optional, so its work is bounded: a large file of repeated lines (the
    # diff weighs every pair of equal lines) gets no hint instead of stalling the turn,
    # and a large rewritten file costs one pass however many lines share an indentation.
    started = time.monotonic()
    blank = "\n" * 6000
    assert changed(blank, blank + "def late():\n    pass\n") == []
    siblings = "def outer():\n" + "".join(f"    x{i} = {i}\n" for i in range(12000))
    assert changed("", siblings + "    \n\tdef inner():\n\t\tpass\n") == ["outer", "inner"]
    assert time.monotonic() - started < 5
    # So is a diff whose common runs are all short, which costs a search per run over what
    # is left: lines changed between unique unchanged ones, a file rewritten around its
    # blank lines.  Past the budget the note is left out (these diffs took 3 s and 6 s
    # to find `scan`, and half a minute at 2,000 lines).
    unique = "def scan():\n" + "".join(f"    k{i}\n    a{i}\n" for i in range(4000))
    assert changed(unique, unique.replace("    a", "    b")) == []
    spaced = "def scan():\n" + "".join(f"\n    a{i}\n" for i in range(600))
    assert changed(spaced, spaced.replace("    a", "    b")) == []
    # a diff within the budget names what encloses a replaced, inserted or deleted line
    small = "def scan():\n" + "".join(f"    k{i}\n    a{i}\n" for i in range(100))
    assert changed(small, small.replace("    a7\n", "    b7\n")) == ["scan"]
    assert changed(small, small.replace("    a7\n", "")) == ["scan"]
    assert changed(small, small + "def tail():\n    pass\n") == ["tail"]
    assert changed(small + "def tail():\n    pass\n", small) == ["scan"]
    assert changed("def tail():\n    pass\n", "") == []
    for path in (
        "tests/test_x.py",
        "pkg/x_test.go",
        "src/a.spec.ts",
        "spec/a_spec.rb",
        "src/__tests__/a.js",
        "FooTests.cs",
        "testing/util.py",
    ):
        assert test_context.is_test_path(path), path
    for path in ("django/db/models/fields.py", "src/contest.py", "latest/run.py"):
        assert not test_context.is_test_path(path), path
    assert test_context.find_referencing_tests(lambda _: None, "/w", [], "/w/a.py") == []


def test_edit_tool_results_list_referencing_tests(tmp_path: Path) -> None:
    """Editing an existing source file appends the tests that mention the changed definitions."""
    setup = (
        "mkdir -p /repo/pkg /repo/tests && cd /repo && "
        "printf 'class Field:\\n    def check(self):\\n        return 1\\n' > pkg/fields.py && "
        "printf 'from pkg.fields import Field\\n\\ndef test_check():\\n"
        "    assert Field().check() == 1\\n' > tests/test_fields.py && "
        "printf 'def test_other():\\n    Field\\n    Field\\n    Field\\n' "
        "> tests/test_other.py && "
        "printf 'x = 1\\n' > tests/test_unrelated.py && printf 'Field\\n' > pkg/notes.txt"
    )
    live = _live_container("python:3.11-slim", setup)
    if live is None:
        pytest.skip("Docker is not available")
    try:
        config = tmp_path / "config.json"
        config.write_text(
            json.dumps(
                {
                    "container": live.id,
                    "workdir": "/repo",
                    "prompt": "p",
                    "model": MODEL,
                    "trajectory": str(tmp_path / "trajectory.jsonl"),
                    "test_context": True,
                }
            )
        )
        harness = coding_sea.ContainerHarness(str(config))
        assert "tests that reference the changed definitions" in harness.system_prompt()
        # an Edit of a source file: snapshot, then the change lands in the container
        edit = {"file_path": "pkg/fields.py", "old_string": "1", "new_string": "2"}
        assert harness.on_tool_call("Edit", edit) == ALLOW
        live.exec_run(["sh", "-c", "sed -i 's/return 1/return 2/' /repo/pkg/fields.py"])
        # edits of test files, missing files and non-string paths are ignored
        harness.on_tool_call("Write", {"file_path": "/repo/tests/test_new.py", "content": "x"})
        harness.on_tool_call("Write", {"file_path": "/repo/pkg/new_module.py", "content": "x"})
        harness.on_tool_call("Edit", {"file_path": 3})
        message = {"type": "function_call_output", "call_id": "c", "output": "Edited"}
        harness.on_llm_call([message])
        note = message["output"]
        assert "code you changed in pkg/fields.py (check, Field" in note
        assert "tests/test_other.py (3)" in note and "tests/test_fields.py (3)" in note
        assert "test_unrelated" not in note and "notes.txt" not in note
        # mentions both names: ranks first
        assert note.index("test_fields.py") < note.index("test_other.py")
        assert note.endswith("before you finish.]")  # nothing follows: no wall-clock note
        events = trajectory_records(tmp_path / "trajectory.jsonl")
        assert [e["tests"] for e in events if e["event"] == "test_context"] == [
            [["tests/test_fields.py", 3], ["tests/test_other.py", 3]]
        ]
        # the same tests are not listed twice; an edit that changed nothing adds nothing
        fields = "/repo/pkg/fields.py"
        harness.on_tool_call("Edit", {"file_path": fields, "old_string": "2", "new_string": "3"})
        live.exec_run(["sh", "-c", "sed -i 's/return 2/return 3/' /repo/pkg/fields.py"])
        harness.on_tool_call("Edit", {"file_path": fields, "old_string": "q", "new_string": "r"})
        again = {"type": "function_call_output", "call_id": "c", "output": "Edited"}
        harness.on_llm_call([again])
        assert "Existing tests" not in again["output"]
        # a file deleted between snapshot and model call is skipped
        harness.on_tool_call("Edit", {"file_path": fields, "old_string": "3", "new_string": "4"})
        live.exec_run(["rm", "/repo/pkg/fields.py"])
        gone = {"type": "function_call_output", "call_id": "c", "output": "Edited"}
        harness.on_llm_call([gone])
        assert "Existing tests" not in gone["output"]
        # the feature is off unless the trial config enables it
        config.write_text(
            json.dumps(
                {
                    "container": live.id,
                    "workdir": "/repo",
                    "prompt": "p",
                    "model": MODEL,
                    "trajectory": str(tmp_path / "t2.jsonl"),
                }
            )
        )
        off = coding_sea.ContainerHarness(str(config))
        off.on_tool_call("Edit", edit)
        assert off.pending_edits == []
        # a path the shell cannot take, a huge file and a binary file never raise out of the hook
        nul = {"file_path": "pkg/\x00bad.py", "old_string": "x", "new_string": "y"}
        assert harness.on_tool_call("Edit", nul) == ALLOW
        assert harness.read_container_file("/repo/pkg/\x00bad.py") is None
        # (the escapes are for tr/printf, not Python: a NUL inside the command
        # makes Docker refuse to start the shell and leaves both files missing)
        setup_big_and_binary = (
            "head -c 500000 /dev/zero | tr '\\0' 'a' > /repo/pkg/big.py; "
            "printf 'a\\0b' > /repo/pkg/bin.py"
        )
        exit_code, out = live.exec_run(["sh", "-c", setup_big_and_binary])
        assert exit_code == 0, out
        assert live.exec_run(["wc", "-c", "/repo/pkg/big.py"])[1].split()[0] == b"500000"
        assert live.exec_run(["cat", "/repo/pkg/bin.py"])[1] == b"a\0b"
        assert harness.read_container_file("/repo/pkg/big.py") is None
        assert harness.read_container_file("/repo/pkg/bin.py") is None
        text = harness.read_container_file("/repo/tests/test_fields.py") or ""
        assert text.startswith("from pkg.fields")
    finally:
        live.remove(force=True)


def test_shell_guards_and_finish_gate(tmp_path: Path) -> None:
    """Destructive commands are blocked, install timeouts lifted, the gate answers one finish."""
    def harness(**extra: object) -> coding_sea.ContainerHarness:
        config = tmp_path / f"config-{len(extra)}.json"
        config.write_text(json.dumps({
            "container": "kiss-test-trial", "workdir": "/app/", "prompt": "p", "model": MODEL,
            "trajectory": str(tmp_path / "trajectory.jsonl"), **extra,
        }))
        return coding_sea.ContainerHarness(str(config))

    # The spellings of the patterns themselves are pinned in
    # ``sorcar/test_shell_guards.py``; here only the harness wiring: the
    # container work dir (``/app``, not the host's) is the protected one.
    plain = harness()
    blocked = coding_sea.DESTRUCTIVE_VERDICT
    for command in ("kill -9 -1", "pkill -f .", "rm -rf /app", "sudo rm -rf /app/", "rm -rf /"):
        assert plain.on_tool_call("Bash", {"command": command}) == refuse(blocked), command
    parallel = {"commands": '["ls", "kill -9 -1"]'}
    assert plain.on_tool_call("run_commands_parallel", parallel) == refuse(blocked)
    assert plain.on_tool_call("run_commands_parallel", {"commands": "kill -9 -1"}) == refuse(
        blocked
    )
    # the array is read as the tool decodes it (leniently: a lone backslash is
    # repaired, a raw newline accepted), not as one raw command when strict JSON fails
    lenient = {"commands": r"""["grep 'a\|b' x.py", "rm -rf /app"]"""}
    assert plain.on_tool_call("run_commands_parallel", lenient) == refuse(blocked)
    for command in ("kill -9 1234", "rm -rf /app/build", "rm -rf /apps", "rm -rf /tmp/x"):
        assert plain.on_tool_call("Bash", {"command": command}) == ALLOW, command
    # a foreground sleep, long or short, is the Bash tool's business (it waits on
    # the running job instead of sleeping): the harness refuses none of them
    for command in ("(make &); sleep 100; tail -3 build.log", "cd /tmp && sleep 60; grep BEST x",
                    "while true; do sleep 10; done", "[ -f x ] && sleep 30s", "sleep 2; cat log",
                    "python3 -c 'import time; time.sleep(100)'", "./sleep 100",
                    "nohup sh -c 'sleep 1; sleep 301' >/dev/null 2>&1 &"):
        assert plain.on_tool_call("Bash", {"command": command}) == ALLOW, command
    assert plain.on_tool_call("run_commands_parallel", {"commands": '["ls", "sleep 20"]'}) == ALLOW
    assert plain.on_tool_call("Bash", {"command": "sleep 100; make", "background": True}) == ALLOW
    # installs and builds get a long timeout in place; other commands keep theirs
    args: dict[str, object] = {"command": "apt-get install -y gcc"}
    assert plain.on_tool_call("Bash", args) == ALLOW and args["timeout_seconds"] == 900
    args = {"command": "pip install numpy", "timeout_seconds": 1800}
    assert plain.on_tool_call("Bash", args) == ALLOW and args["timeout_seconds"] == 1800
    args = {"command": "make -j4", "timeout_seconds": "bad"}
    assert plain.on_tool_call("Bash", args) == ALLOW and args["timeout_seconds"] == 900
    args = {"command": "ls -la", "timeout_seconds": 30}
    assert plain.on_tool_call("Bash", args) == ALLOW and args["timeout_seconds"] == 30
    # P162-1: an install the host Bash tool lifts (any shell reading of it) is lifted here too
    for command in ('X="a b" pip install x', "pip \\\ninstall x", 'p"ip" install x'):
        args = {"command": command, "timeout_seconds": 30}
        assert plain.on_tool_call("Bash", args) == ALLOW and args["timeout_seconds"] == 900
    # a Bash call without a timeout gets the trial's default, not the tool's 30 s
    args = {"command": "pytest -q"}
    assert plain.on_tool_call("Bash", args) == ALLOW
    assert args["timeout_seconds"] == coding_sea.DEFAULT_SHELL_TIMEOUT
    # a here-document, a Python rewrite or a multi-line sed -i is the Bash tool's
    # business too (it applies a rewrite as a Write/Edit through the agent): the
    # harness lets them all through, a target resolved at run time included
    for command in ("cat > /app/x.py <<'EOF'\nprint(1)\nEOF", "cat <<EOF | tee /app/x\nhi\nEOF",
                    "ls\ncat <<EOF >> /app/log\nline\nEOF",
                    "python3 - <<'EOF'\nprint(open('/app/x').read())\nEOF",
                    "cat <<EOF\nhello\nEOF", "grep -c '<<' /app/x.py > /dev/null",
                    "cmd 2>&1 | head", "cat > \"$OUT\" <<EOF\nx\nEOF",
                    "sed -i 's/a/b\\nc/' /app/x.py",
                    "cat > run.sh <<'EOF'\n#!/bin/sh\nsleep 100\nEOF"):
        assert plain.on_tool_call("Bash", {"command": command}) == ALLOW, command
    assert plain.on_tool_call("run_commands_parallel",
                              {"commands": '["ls", "cat > /app/x <<EOF\\nx\\nEOF"]'}) == ALLOW
    args = {"commands": '["npm install", "cargo build"]', "timeout_seconds": 120}
    assert plain.on_tool_call("run_commands_parallel", args) == ALLOW
    assert args["timeout_seconds"] == 900
    args = {"commands": r"""["grep 'a\|b' x.py", "pip install numpy"]""", "timeout_seconds": 120}
    assert plain.on_tool_call("run_commands_parallel", args) == ALLOW
    assert args["timeout_seconds"] == 900
    # The tool's own default (1800 s) is already long enough.
    args = {"commands": '["npm install"]'}
    assert plain.on_tool_call("run_commands_parallel", args) == ALLOW
    assert "timeout_seconds" not in args
    # An unparsable list is treated as one command.
    args = {"commands": "not json; make", "timeout_seconds": 60}
    assert plain.on_tool_call("run_commands_parallel", args) == ALLOW
    assert args["timeout_seconds"] == 900
    args = {"commands": '{"a": 1}'}
    assert plain.on_tool_call("run_commands_parallel", args) == ALLOW
    assert "timeout_seconds" not in args
    assert plain.on_tool_call("Bash", {"command": 42}) == ALLOW
    assert plain.on_tool_call("Bash", {}) == ALLOW
    # no gate by default: every finish passes
    assert plain.on_tool_call("finish", {"success": True}) == ALLOW
    assert plain.on_tool_call("finish", {}) == ALLOW
    gated = harness(finish_gate=True)
    assert gated.on_tool_call("finish", {"success": False}) == ALLOW
    # an implicit (text-only) finish is vetoed once; the second is logged and let go
    veto = refuse(coding_sea.IMPLICIT_FINISH_VERDICT)
    assert gated.on_tool_call("finish", {}) == veto
    assert gated.on_tool_call("finish", {}) == ALLOW
    assert coding_sea.ended_unchecked(tmp_path / "trajectory.jsonl")
    # no clock: a success claim is checked at once.  No container here, so the
    # agent's verifier is "missing": refused up to MAX_VERIFIER_REFUSALS
    # times, then the run is let go, as a finish no check vouched for
    verdict = coding_sea.VERIFIER_MISSING_VERDICT.format(path=coding_sea.VERIFIER_PATH)
    rounds = coding_sea.MAX_GATE_ROUNDS
    assert gated.on_tool_call("finish", {"success": "true"}) == refuse(
        coding_sea.gate_refusal(1, rounds, [verdict]))
    for round_number in range(2, coding_sea.MAX_VERIFIER_REFUSALS + 1):
        assert gated.on_tool_call("finish", {"success": True}) == refuse(
            coding_sea.gate_refusal(round_number, rounds, [verdict]))
    trajectory = tmp_path / "trajectory.jsonl"
    before = trajectory.stat().st_size
    assert not coding_sea.ended_unchecked(trajectory, before)
    # past the cap the finish goes through as unverified, with the caveat on the summary
    capped: dict[str, object] = {"success": True}
    assert gated.on_tool_call("finish", capped) == ALLOW
    assert "Delivered after 3 refused finish rounds" in str(capped["summary_in_html"])
    assert "Checks did not run: the agent&#x27;s verifier" in str(capped["summary_in_html"])
    assert gated.on_tool_call("finish", {}) == ALLOW
    assert coding_sea.ended_unchecked(trajectory, before)
    unverified = [e for e in coding_sea.trajectory_events(trajectory, before)
                  if e["event"] == "unverified_finish"]
    assert [e["refusals"] for e in unverified] == [3]
    gated2 = harness(finish_gate=True, workdir="/testbed")
    assert gated2.on_tool_call("finish", {"success": True}) == refuse(
        coding_sea.gate_refusal(1, rounds, [verdict]))
    assert gated2.on_tool_call("Bash", {"command": "rm -rf /testbed"}) == refuse(blocked)
    assert gated2.on_tool_call("Bash", {"command": "rm -rf /app"}) == ALLOW
    # the ledger gate: an edit under the workdir is refused (twice at most) until
    # the ledger exists; the ledger and verifier themselves live outside it
    ledger = refuse(coding_sea.LEDGER_VERDICT.format(workdir="/testbed",
                                                      ledger=coding_sea.LEDGER_PATH))
    assert gated2.on_tool_call("Write", {"file_path": coding_sea.LEDGER_PATH, "content": "x"}) \
        == ALLOW
    assert gated2.on_tool_call("Edit", {"file_path": "/testbed/a.py", "old_string": "a",
                                        "new_string": "b"}) == ledger
    assert gated2.on_tool_call("Write", {"file_path": "b.py", "content": ""}) == ledger
    assert gated2.on_tool_call("Write", {"file_path": "/testbed/c.py", "content": ""}) == ALLOW
    assert gated2.on_tool_call("Write", {"file_path": 7, "content": ""}) == ALLOW
    # a heredoc among run_commands_parallel's commands is an edit too, in an array
    # only the tool's lenient decoder reads (a lone backslash, raw newlines)
    gated3 = harness(finish_gate=True, workdir="/testbed")
    for commands in (r"""["grep 'a\|b' x.py", "cat > app.py <<EOF\nx\nEOF"]""",
                     '["cat > /testbed/app.py <<EOF\nx\nEOF"]'):
        assert gated3.on_tool_call("run_commands_parallel", {"commands": commands}) == ledger
    assert plain.on_tool_call("Write", {"file_path": "/app/x", "content": ""}) == ALLOW  # no gate
    events = trajectory_records(tmp_path / "trajectory.jsonl")
    gate_events = [e for e in events
                   if e.get("tool") == "finish" and e["args"].get("success") is True]
    assert [e["blocked"] for e in gate_events] == [False, True, True, False, True]
    # four gated success claims ran the verifier (the fifth claim was past the refusal
    # cap: skipped), and the give-up ran it once more
    assert [e["result"] for e in events if e["event"] == "verifier"] == ["missing"] * 5
    stages = [(e["stage"], e["outcome"]) for e in events if e["event"] == "gate_stage"]
    assert stages.count(("verifier", "skipped")) == 1 and stages.count(("verifier", "fail")) == 4
    assert [e["turn"] for e in events if e["event"] == "implicit_finish"] == [0, 0]
    # the prompt carries the environment rule and no benchmark-specific wording; the trial
    # config takes the gate from the environment
    prompt = plain.system_prompt()
    assert "Leave the environment as the task expects to find it" in prompt
    assert coding_sea.VERIFIER_PATH in prompt and coding_sea.LEDGER_PATH in prompt
    assert "bash_job" in prompt and "nohup" not in prompt and "minutes in" not in prompt
    assert f"defaults to {coding_sea.DEFAULT_SHELL_TIMEOUT}" in prompt
    assert "byte for byte" not in prompt
    assert "checker" not in prompt.lower()
    assert "no internet" not in prompt.lower()
    # the independent check and the reading check are mentioned only when a
    # model is configured for them
    assert f"up to {coding_sea.MAX_GATE_ROUNDS} rounds" in prompt
    assert coding_sea.READING_NOTE not in prompt and coding_sea.BLIND_NOTE not in prompt
    assert coding_sea.BLIND_MENTION not in prompt and "independent check" not in prompt
    with_blind = harness(finish_gate=True, blind_verifier="m").system_prompt()
    assert coding_sea.BLIND_NOTE in with_blind and coding_sea.READING_NOTE not in with_blind
    assert f"runs your verifier{coding_sea.BLIND_MENTION} and one read-only review" in with_blind
    with_reading = harness(reading_check="m").system_prompt()
    assert coding_sea.READING_NOTE in with_reading and coding_sea.BLIND_NOTE not in with_reading
    assert coding_sea.BLIND_MENTION not in with_reading
    assert plain.settings()["model_config"] is None
    tuned = harness(model_config={"output_config": {"effort": "medium"}})
    assert tuned.settings()["model_config"] == {"output_config": {"effort": "medium"}}


def test_generated_trial_sea_binds_to_a_shared_harness(tmp_path: Path) -> None:
    """The generated ``sea.py`` defines one ``BaseSea`` class delegating to the shared harness.

    The file is loaded twice: once as a plain module (to check the class
    it defines and the harness instance it binds) and once through the
    daemon's ``load_sea`` / ``evaluate_sea`` (to check what the run gets:
    the config's prompt, the harness's system prompt as a replacement,
    both hooks, no tools hook).
    """
    trial = {"container": "kiss-test-trial", "workdir": "/app", "prompt": "p", "model": MODEL}
    sea_path = coding_sea.write_trial_sea(tmp_path / "sea-trial", trial)
    config = json.loads((tmp_path / "sea-trial" / "config.json").read_text())
    assert config["trajectory"] == str(tmp_path / "sea-trial" / "trajectory.jsonl")
    assert config["work_dir"] == str(tmp_path / "sea-trial")
    spec = importlib.util.spec_from_file_location("generated_trial_sea", sea_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sea = module.TrialSea()
    assert isinstance(sea, BaseSea)
    harness = coding_sea.ContainerHarness.shared(str(tmp_path / "sea-trial" / "config.json"))
    assert vars(sea)["_harness"] is harness
    # ``prompt(task)`` is the SEA method: the config's instruction wins
    # over the runner's task label.
    assert sea.prompt("label") == "p"
    settings = sea.settings({"chat_id": "c1", "model": "x"})
    assert "prompt" not in settings
    assert settings["chat_id"] == "c1"  # the caller's key survives
    assert settings["model"] == MODEL  # the harness's key wins
    assert settings["docker_image"] == "container:kiss-test-trial"
    assert settings["work_dir"] == str(tmp_path / "sea-trial")
    assert settings["model_config"] is None
    # The trial's effective settings: a worker (no browser, no memory),
    # see ``ContainerHarness.settings``.
    resolved = sea_commands.sea_settings(sea_path)
    assert resolved["use_web_tools"] is False
    assert resolved["use_memory"] is False
    assert sea.tool_call_hook("Bash", {"command": "ls"}) == ALLOW
    # ``llm_call_hook`` delegates to the harness: the call is counted and
    # logged before the liveness check, which ends the trial when a Docker
    # daemon is running and "kiss-test-trial" (never started) is not found.
    assert harness.turns == 0
    with contextlib.suppress(BudgetExceededError):
        assert sea.llm_call_hook([{"role": "user", "content": "x"}]) == [
            {"role": "user", "content": "x"}
        ]
    assert harness.turns == 1
    events = trajectory_records(tmp_path / "sea-trial" / "trajectory.jsonl")
    # the first model call records the shell the checks will run with (no
    # container here: no path, no digest) before the call itself
    assert [e["event"] for e in events if e["event"] != "container_gone"] == [
        "tool_call", "shell_baseline", "llm_call",
    ]
    assert events[1] == {**events[1], "turn": 1, "path": "bash", "sha256": None}
    assert events[2]["turn"] == 1
    assert sea.system_prompt("ASSEMBLED") == harness.system_prompt()
    assert "ASSEMBLED" not in sea.system_prompt("ASSEMBLED")

    loaded = sea_commands.load_sea(sea_path)
    assert type(loaded).__name__ == "TrialSea" and loaded.path == sea_path
    assert vars(loaded)["_harness"] is harness  # every load of the trial shares its state
    run = sea_commands.evaluate_sea([loaded], "label", "task-1")
    assert run.prompt == "p"
    assert run.settings == resolved
    # ``tools`` puts the trial's own ``finish`` first, adds the harness's
    # checkpoint tools to the built-ins and drops ``summary`` and ``decide``;
    # with no ``summary`` tool the root layer's ten-step summary cadence never
    # marks a summary due.
    def summary(description: str) -> str:
        return description

    def decide(state: str, questions: str) -> str:
        return state

    assert [t.__name__ for t in run.tools_hook([print, summary, decide])] == [
        "finish", "print", "checkpoint", "rollback",
    ]
    assert loaded.has_summary_tool is False
    for step in range(1, 11):
        BaseSea.llm_response_hook(loaded, LLMReply("", [], step=step))
    assert loaded.step == 10 and loaded.summary_due is False
    assert BaseSea.tool_call_hook(loaded, "Bash", {"command": "ls"}) == ALLOW
    assert run.system_prompt_hook("ASSEMBLED") == harness.system_prompt()
    assert run.tool_call_hook("ask_user_question", {"question": "?"}) != ALLOW
    assert run.tool_call_hook("Bash", {"command": "ls"}) == ALLOW
    # The cached harness is the one of the config it read.  A config rewritten within the
    # file system's time stamp granularity (the same mtime, another trial) gets another
    # harness with fresh counters; an untouched config keeps the one it has.
    config_path = tmp_path / "sea-trial" / "config.json"
    assert coding_sea.ContainerHarness.shared(str(config_path)) is harness
    stamp = config_path.stat()
    config_path.write_text(config_path.read_text().replace("kiss-test-trial", "kiss-test-rerun"))
    os.utime(config_path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    rerun = coding_sea.ContainerHarness.shared(str(config_path))
    assert rerun is not harness and (rerun.container, rerun.turns) == ("kiss-test-rerun", 0)
    assert coding_sea.ContainerHarness.shared(str(config_path)) is rerun


@pytest.mark.skipif(os.name == "nt", reason="Windows replaces no file a reader holds open")
def test_a_trial_rewritten_under_a_reader_is_published_whole(tmp_path: Path) -> None:
    """Writing a trial again replaces its files; it never empties one in place.

    A daemon in the middle of loading the earlier trial holds that trial's
    config and SEA: after the rewrite both still read whole, in the earlier
    text, and the paths hold the new trial's files.
    """
    trial = {"container": "kiss-test-first", "workdir": "/app", "prompt": "p", "model": MODEL}
    sea_path = coding_sea.write_trial_sea(tmp_path, trial)
    config_path = tmp_path / "config.json"
    first = (config_path.read_text(), sea_path.read_text())
    with open(config_path) as config, open(sea_path) as sea:
        coding_sea.write_trial_sea(tmp_path, trial | {"container": "kiss-test-second"})
        assert (config.read(), sea.read()) == first
    assert json.loads(config_path.read_text())["container"] == "kiss-test-second"
    assert sea_path.read_text() == first[1]
    stamp, text = coding_sea.config_state(str(config_path))
    assert (stamp, text) == (config_path.stat().st_mtime_ns, config_path.read_text())
    # The read waits only for a config being published, and only on Windows, where its open
    # fails meanwhile (E1-RR10; that loop's tests are test_read_waits_for_in_flight_replace.py).
    with pytest.raises(FileNotFoundError):
        coding_sea.config_state(str(tmp_path / "no-trial" / "config.json"))


def _loaded_trial(trial_dir: Path) -> BaseSea:
    """The daemon's own load of a trial SEA written into *trial_dir*."""
    trial = {"container": "kiss-test-trial", "workdir": "/app", "prompt": "p", "model": MODEL}
    return sea_commands.load_sea(coding_sea.write_trial_sea(trial_dir, trial))


def test_a_harness_lives_while_its_trial_is_live_or_recent(tmp_path: Path) -> None:
    """A trial that is over leaves no harness behind once later trials took its place.

    Another load of a trial gets the harness the trial has (its turn counter
    goes on) while a SEA of the trial is alive, or the trial is one of the
    ``MAX_IDLE_HARNESSES`` asked for last.  After that the harness is gone,
    though the loader still holds the generated module.
    """
    sea = _loaded_trial(tmp_path / "ended")
    sea_path = tmp_path / "ended" / "sea.py"
    harness = weakref.ref(vars(sea)["_harness"])
    del sea
    gc.collect()
    again = sea_commands.load_sea(sea_path)  # no SEA was left, but the trial is recent
    assert harness() is not None and vars(again)["_harness"] is harness()
    for later in range(coding_sea.MAX_IDLE_HARNESSES):
        _loaded_trial(tmp_path / f"later-{later}")
    gc.collect()
    last = sea_commands.load_sea(sea_path)  # no longer recent, but ``again`` is alive
    assert harness() is not None and vars(last)["_harness"] is harness()
    del again, last
    for later in range(coding_sea.MAX_IDLE_HARNESSES):
        _loaded_trial(tmp_path / f"later-{later}")
    gc.collect()
    assert harness() is None


def _docker_client() -> Any:
    """A Docker client that answered a ping, or ``None`` when no daemon is reachable."""
    try:
        client = docker.from_env()
        client.ping()
    except Exception:
        return None
    return client


def _live_container(image: str, setup: str) -> Any:
    """A running container of *image* after *setup* ran in it, or ``None`` without Docker.

    ``None`` also when *image* is not pulled yet (or is removed while
    this runs): ``containers.run`` would pull it with no deadline, and
    these tests skip rather than wait on the network, so the container
    is created, which never pulls, and then started.  The caller removes
    the container in a ``finally``; one whose run was killed before that
    ends by itself after an hour, and the Docker daemon then removes it.
    """
    client = _docker_client()
    if client is None:
        return None
    try:
        live = client.containers.create(image, "sleep 3600", auto_remove=True)
    except docker.errors.ImageNotFound:  # type: ignore[attr-defined]
        return None
    # For each forced removal by a caller dockerd logs "error removing container ... already in
    # progress": its own auto-removal met the caller's, which goes through.
    try:
        live.start()
        exit_code, out = live.exec_run(["sh", "-c", setup])
        assert exit_code == 0, out
    except BaseException:
        live.remove(force=True)
        raise
    return live


def _wait_until(harness: Any, wanted: str, present: bool) -> None:
    """Poll the container's process table until a command starting with *wanted* is (not) there."""
    end = time.monotonic() + 30.0
    while True:
        cmds = [cmd for _pid, cmd in harness.process_snapshot().values()]
        if any(cmd.startswith(wanted) for cmd in cmds) == present:
            return
        state = "did not appear" if present else "did not exit"
        assert time.monotonic() < end, f"{wanted!r} {state}: {cmds}"
        time.sleep(0.1)


def test_shell_notes_report_survivors_and_changed_inputs(tmp_path: Path) -> None:
    """Shell results name the processes a call left running and the pre-existing files it changed.

    The notes are facts the model cannot otherwise see: a ``nohup ... &``
    survivor, a kill that missed, an input file rewritten in place.  Files
    the agent edits with Edit/Write are its own and are not reported; each
    changed file is reported once.
    """
    live = _live_container(
        "python:3.11-slim",
        "mkdir -p /app/sub && printf 'a,b\\n1,2\\n' > /app/data.csv && echo x > /app/sub/keep.txt "
        "&& echo y > /app/gone.txt && echo z > /app/mine.py && echo r > /app/real.txt "
        "&& ln -s real.txt /app/link.txt && echo e > /app/extra.txt && echo l > /app/last.txt",
    )
    if live is None:
        pytest.skip("Docker is not available")
    try:
        config = tmp_path / "config.json"
        config.write_text(json.dumps({
            "container": live.id, "workdir": "/app", "prompt": "Do the task.", "model": MODEL,
            "trajectory": str(tmp_path / "trajectory.jsonl"),
        }))
        harness = coding_sea.ContainerHarness(str(config))
        # The task statement carries the workdir listing; the model cannot be switched.
        prompt = harness.prompt()
        assert prompt.startswith("Do the task.") and "data.csv" in prompt
        assert "ls -la /app" in prompt
        assert harness.on_tool_call("set_model", {"model_name": "x"}) != ALLOW
        # First model call: baseline of the workdir; no shell ran, so no notes.
        user = {"role": "user", "content": "Do the task."}
        assert harness.on_llm_call([user]) == [user]
        assert set(harness.file_baseline or {}) == {
            "/app/data.csv", "/app/sub/keep.txt", "/app/gone.txt", "/app/mine.py",
            "/app/real.txt", "/app/extra.txt", "/app/last.txt"}

        def shell(command: str, *exited: str, running: tuple[str, ...] = ()) -> dict[str, Any]:
            """Run *command* as one tool call; *exited* names the processes that must be
            gone from the container, and *running* those that must run there (a
            background child past its ``exec``), before the post-call snapshot is taken."""
            assert harness.on_tool_call("Bash", {"command": command}) == ALLOW
            live.exec_run(["sh", "-c", command])
            for wanted in exited:
                _wait_until(harness, wanted, present=False)
            for wanted in running:
                _wait_until(harness, wanted, present=True)
            result = {"role": "tool", "content": "ran"}
            harness.on_llm_call([result])
            return result

        def kill_tracked(*exited: str) -> dict[str, Any]:
            """Kill the processes the harness tracks, each by its pid, as one tool call
            (the gate allows a ``kill`` whose pids it can read); *exited* as for ``shell``."""
            pids = " ".join(str(pid) for pid, _start in sorted(harness.tracked_pids))
            return shell(f"kill {pids}", *exited)

        # A background process that outlives its call is reported once, with its pid.
        result = shell("cd /app && nohup sleep 300 >/dev/null 2>&1 &", running=("sleep 300",))
        assert "started by your last shell command(s) are still running" in result["content"]
        assert "sleep 300" in result["content"]
        # An unrelated command: no repeat.
        assert shell("echo hi")["content"] == "ran"
        # A kill that misses keeps the survivor alive: the note comes back.
        result = shell("kill 999999 2>/dev/null; true")
        assert "still running after your last shell" in result["content"]
        assert "sleep 300" in result["content"]
        # ... a kill on a later line of the command, or of a parallel command, included
        assert "sleep 300" in shell("true\nkill 999999 2>/dev/null; true")["content"]
        parallel = {"commands": '["true\\nkill 999999 2>/dev/null; true"]'}
        assert harness.on_tool_call("run_commands_parallel", parallel) == ALLOW
        result = {"role": "tool", "content": "ran"}
        harness.on_llm_call([result])
        assert "still running after your last shell" in result["content"]
        # A kill that lands: nothing left to report.
        result = kill_tracked("sleep 300")
        assert "still running" not in result["content"] and harness.tracked_pids == set()
        # Children a reported process spawns later (a build's compiler steps) are tracked
        # silently: no note per turn, but a missed kill lists them with their parent.
        result = shell("cd /app && nohup sh -c 'sleep 1; sleep 301' >/dev/null 2>&1 &",
                       running=("sh -c sleep 1; sleep 301",))
        assert "started by your last shell command(s)" in result["content"]
        assert "sleep 1; sleep 301" in result["content"]
        _wait_until(harness, "sleep 301", present=True)
        assert shell("true")["content"] == "ran"
        result = shell("kill 999999 2>/dev/null; true")
        assert "still running after your last shell" in result["content"]
        assert "sleep 301" in result["content"]
        result = kill_tracked("sleep 301")
        assert "still running" not in result["content"] and harness.tracked_pids == set()
        # A child born between turns is adopted at the next call's start, so it stays
        # tracked when its parent exits during that call and is orphaned to pid 1; a
        # tracked shell that exec()s the program keeps its (pid, start time) identity.
        # The two background shells block on marker files, so the test decides
        # exactly when sleep 303 is born (between turns) and when its parent exits
        # (inside the next call, before that call's post-call snapshot, so the
        # snapshot cannot adopt sleep 303 through a still-live parent) instead of
        # racing wall-clock sleeps.
        wait_go1 = "while [ ! -f /tmp/go1 ]; do sleep 0.05; done"
        wait_go2 = "while [ ! -f /tmp/go2 ]; do sleep 0.05; done"
        result = shell(
            f"cd /app && nohup sh -c '{wait_go1}; exec sleep 302' >/dev/null 2>&1 & "
            f"cd /app && nohup sh -c '{wait_go1}; sleep 303 & {wait_go2}' >/dev/null 2>&1 &",
            running=(f"sh -c {wait_go1}; exec sleep 302", f"sh -c {wait_go1}; sleep 303"),
        )
        assert "started by your last shell command(s)" in result["content"]
        assert not [cmd for _pid, cmd in (harness.process_snapshot() or {}).values()
                    if cmd.startswith("sleep 303")]
        live.exec_run(["touch", "/tmp/go1"])
        _wait_until(harness, "sleep 303", present=True)
        _wait_until(harness, "sleep 302", present=True)
        result = shell("touch /tmp/go2", "sh -c while [ ! -f /tmp/go1 ]")
        assert result["content"] == "ran"
        assert [cmd for _pid, cmd in (harness.process_snapshot() or {}).values()
                if cmd.startswith("sleep 303")]
        result = shell("kill 999999 2>/dev/null; true")
        assert "still running after your last shell" in result["content"]
        assert "sleep 303 (parent 1)" in result["content"]
        assert "sleep 302 (parent 1)" in result["content"]
        result = kill_tracked("sleep 302", "sleep 303")
        assert "still running" not in result["content"] and harness.tracked_pids == set()
        # Pre-existing files changed or deleted by the shell are named once, with the size change.
        result = shell("printf '1,2\\n3,4\\n5,6\\n' > /app/data.csv && rm /app/gone.txt")
        assert "changed pre-existing files under /app" in result["content"]
        assert "/app/data.csv (size 8 -> 12)" in result["content"]
        assert "/app/gone.txt (deleted)" in result["content"]
        assert "keep.txt" not in result["content"]
        assert "changed pre-existing" not in shell("echo again >> /app/data.csv")["content"]
        # A file the agent edits itself is its own business.
        edit = {"file_path": "mine.py", "old_string": "z", "new_string": "w"}
        assert harness.on_tool_call("Edit", edit) == ALLOW
        assert "changed pre-existing" not in shell("echo w > /app/mine.py")["content"]
        # New files are not inputs; a same-content rewrite counts as modified (mtime moved).
        result = shell("echo new > /app/new.txt && touch /app/sub/keep.txt")
        assert "new.txt" not in result["content"]
        assert "/app/sub/keep.txt (modified)" in result["content"]
        # An edit through a symlink owns the target too.
        assert harness.on_tool_call("Write", {"file_path": "link.txt", "content": "q"}) == ALLOW
        assert {"/app/link.txt", "/app/real.txt"} <= harness.owned_files
        assert "changed pre-existing" not in shell("echo q > /app/link.txt")["content"]
        # A note that finds no tool result waits for the next one instead of vanishing.
        assert harness.on_tool_call("Bash", {"command": "rm /app/extra.txt"}) == ALLOW
        live.exec_run(["sh", "-c", "rm /app/extra.txt"])
        text_only = {"role": "assistant", "content": "thinking"}
        harness.on_llm_call([text_only])
        assert text_only == {"role": "assistant", "content": "thinking"} and harness.pending_notes
        assert "/app/extra.txt (deleted)" in shell("true")["content"] and not harness.pending_notes
        # Deleting every tracked file is still a deletion, not "tracking unavailable".
        result = shell("rm /app/data.csv /app/mine.py /app/real.txt /app/new.txt "
                       "/app/sub/keep.txt /app/last.txt")
        assert "/app/last.txt (deleted)" in result["content"] and harness.file_snapshot() == {}
        events = trajectory_records(tmp_path / "trajectory.jsonl")
        assert [e["event"] for e in events].count("shell_note") == 12
    finally:
        live.remove(force=True)


def test_shell_notes_adopt_survivors_as_jobs(tmp_path: Path) -> None:
    """A survivor of a foreground call becomes a background job, named with its log in the note.

    The registry is the one behind the run's real ``bash_job`` tool (the
    harness takes it from the toolset the agent builds), so the job is
    waited on with ``bash_job`` and recorded for the gate's exit codes.
    The log is read off the command's redirection, relative to a ``cd``
    in the command or the workdir; a survivor without one gets no log.
    The processes of a job the registry already knows (a started job, an
    adopted job's watcher) are not reported again; a survivor the
    registry cannot adopt keeps the plain wording.
    """
    from kiss.agents.sorcar.sorcar_agent import SorcarAgent

    # The log parser: a quoted cd, adjacent and repeated redirections (the last one
    # counts), escapes in a target and an escaped operator, other descriptors.
    assert coding_sea.command_logs("cd '/a b' && x >/tmp/1.log>2.log 2>&1 &", "/w") == [
        ("x >/tmp/1.log>2.log 2>&1", "/a b/2.log")]
    assert coding_sea.command_logs(
        "printf R > /t/a\\;b.log; y \\> z.log; w 2> e.log; v >&2; u >/dev/null", "/w",
    ) == [("printf R > /t/a\\;b.log", "/t/a;b.log")]
    live = _live_container("python:3.11-slim", "mkdir -p /app/sub '/app/run dir'")
    if live is None:
        pytest.skip("Docker is not available")
    agent = SorcarAgent("coding-adopt")
    agent._use_web_tools = False
    agent.docker_manager = DockerManager(f"container:{live.id}", workdir="/app")
    try:
        agent.docker_manager.open()
        config = tmp_path / "config.json"
        config.write_text(json.dumps({
            "container": live.id, "workdir": "/app", "prompt": "Do the task.", "model": MODEL,
            "trajectory": str(tmp_path / "trajectory.jsonl"),
        }))
        harness = coding_sea.ContainerHarness(str(config))
        tools = {t.__name__: t for t in harness.tools(agent._get_tools())}
        assert harness.jobs is agent._container_jobs
        harness.on_llm_call([{"role": "user", "content": "Do the task."}])

        def shell(command: str, *running: str, **kwargs: Any) -> str:
            """Run *command* as one ``Bash`` tool call of a turn; the result with the notes.

            *running* names the programs the command leaves in the background: the
            post-call snapshot is taken once each runs (a shell that has forked one
            but not yet exec()ed it would be recorded under the shell's name).
            """
            assert harness.on_tool_call("Bash", {"command": command, **kwargs}) == ALLOW
            result = {"role": "tool", "content": str(tools["Bash"](command, "run", **kwargs))}
            for wanted in running:
                _wait_until(harness, wanted, present=True)
            harness.on_llm_call([result])
            return result["content"]

        # The survivors stand in as ``tail -s N -f /dev/null`` (a literal ``sleep N``
        # behind ``nohup`` is refused as a polling turn by the shell guard).
        # The log is the redirection's target, resolved against the command's cd
        # (a quoted directory is one word; the last of two redirections is the one).
        note = shell("cd '/app/run dir' && nohup sh -c 'echo begun; exec tail -s 300 -f /dev/null' "
                     "> /app/other.log > run.log 2>&1 &", "tail -s 300 ")
        match = re.search(r"left running as job (\w+) \(tail -s 300 -f /dev/null, "
                          r"log /app/run dir/run.log\)", note)
        assert match is not None, note
        job_id = match.group(1)
        assert note.endswith(coding_sea.ADOPTED_HINT) and "(parent " not in note
        assert harness.background_jobs[job_id] == "tail -s 300 -f /dev/null"
        assert harness.jobs is not None and harness.jobs.last_running() == job_id
        waited = tools["bash_job"](job_id, action="wait", timeout_seconds=10, until="^begun$")
        assert waited.startswith(f"Job {job_id}: tail -s 300 -f /dev/null\nstatus: running")
        assert waited.rstrip().endswith("begun")
        # Nothing new the next turn: the watcher and its sleeps are the job's.
        assert shell("echo quiet") == "quiet\n"
        # No redirection: no log.  A command line the shell rewrote (quotes) still
        # gets the only log of the turn; /dev/null is no log.
        note = shell("nohup sh -c 'exec tail -s 301 -f /dev/null' >/dev/null 2>&1 & "
                     "nohup sh -c 'exec tail -s 302 -f /dev/null' &",
                     "tail -s 301 ", "tail -s 302 ")
        for seconds in (301, 302):
            assert re.search(
                rf"left running as job \w+ \(tail -s {seconds} -f /dev/null, no log\)", note,
            ), note
        note = shell("nohup python3 -c 'import time; time.sleep(303)' > /app/py.log 2>&1 &",
                     "python3 -c import time; time.sleep(303)")
        assert re.search(r"left running as job \w+ \(python3 -c import time; time.sleep\(303\), "
                         r"log /app/py.log\)", note), note
        # A job the registry started is its own: no survivors note for its processes.
        started = shell("sleep 304", background=True)
        assert started.startswith("Started background job ") and "Harness note" not in started
        # A survivor the registry cannot adopt keeps the plain wording.
        live.exec_run(["sh", "-c", f"mv {JOBS_DIR} {JOBS_DIR}.bak && touch {JOBS_DIR}"])
        try:
            note = shell("nohup sh -c 'exec tail -s 305 -f /dev/null' >/dev/null 2>&1 &",
                         "tail -s 305 ")
        finally:
            live.exec_run(["sh", "-c", f"rm -f {JOBS_DIR}; mv {JOBS_DIR}.bak {JOBS_DIR}"])
        assert re.search(r"still running: \d+ tail -s 305 -f /dev/null \(parent 1\)\. Before",
                         note), note
        assert "left running" not in note
        # Every survivor is adopted; past the listing cap the rest are only counted.
        known = set(harness.background_jobs)
        note = shell("for i in $(seq 310 318); do nohup sleep $i >/dev/null 2>&1 & done",
                     *(f"sleep {i}" for i in range(310, 319)))
        assert note.count("left running as job") == 8 and "; and 1 more. Before" in note
        assert sorted(cmd for job, cmd in harness.background_jobs.items() if job not in known) == [
            f"sleep {i}" for i in range(310, 319)]
        # A process listing the container cannot give (it is paused: the exec fails) is
        # not an empty process table.  Failing before the command, it makes no survivor
        # of what ran before the turn (the container's init, the earlier jobs); failing
        # after it, it drops none of the tracked processes.
        known, tracked = set(harness.background_jobs), set(harness.tracked_pids)
        live.pause()
        try:
            assert harness.on_tool_call("Bash", {"command": "pwd"}) == ALLOW
        finally:
            live.unpause()
        quiet = {"role": "tool", "content": "/app\n"}
        harness.on_llm_call([quiet])
        assert harness.on_tool_call("Bash", {"command": "pwd"}) == ALLOW
        live.pause()
        try:
            notes = harness.shell_notes()
        finally:
            live.unpause()
        assert (quiet["content"], set(harness.background_jobs), notes, harness.tracked_pids) == (
            "/app\n", known, [], tracked) and tracked
        # Neither is a listing that ran without one of its helpers (an image without
        # `head`, here until the turn's command puts it back): it lists nothing, its
        # own shell included, and succeeds.  The command that restores the helper makes
        # no survivor of the container's init and the earlier jobs.
        head = live.exec_run(["sh", "-c", "command -v head"]).output.decode().strip()
        assert live.exec_run(["mv", head, "/tmp/head.away"]).exit_code == 0
        assert harness.process_snapshot() is None
        restored = shell(f"mv /tmp/head.away {head}")
        assert "Harness note" not in restored and harness.process_snapshot()
        assert (set(harness.background_jobs), harness.tracked_pids) == (known, tracked)
        # A process whose name holds a line break (here written to /proc/self/comm) is
        # one record: read line by line it was dropped, so the first census after it
        # took another name found a "new" process that no command of the turn started.
        named = ("import os, time; os.write(os.open('/proc/self/comm', os.O_WRONLY), b'a\\nb'); "
                 "open('/tmp/named', 'w').close()\n"
                 "while not os.path.exists('/tmp/named.done'): time.sleep(0.1)")
        live.exec_run(["python3", "-c", named], detach=True)
        marked = live.exec_run(["sh", "-c", "i=0; until [ -e /tmp/named ]; do "
                                "i=$((i+1)); [ $i -le 300 ] || exit 1; sleep 0.1; done"])
        census = harness.process_snapshot() or {}
        assert marked.exit_code == 0 and live.exec_run(["touch", "/tmp/named.done"]).exit_code == 0
        assert [cmd for _ppid, cmd in census.values() if "os.O_WRONLY" in cmd]
        # A listed survivor whose pid another process has by now (it ended, the kernel
        # gave the pid away: another start time) is not adopted in that process's place.
        (pid, start), info = next(
            (key, info) for key, info in (harness.process_snapshot() or {}).items()
            if info[1] == "sleep 318")
        note = harness.survivors_note({(pid, start + "0"): info}, [])
        assert f"still running: {pid} sleep 318 (parent " in note and "left running" not in note
        assert set(harness.background_jobs) == known
        events = trajectory_records(tmp_path / "trajectory.jsonl")
        failed = [e for e in events if e["event"] == "adopt_failed"]
        assert len(failed) == 2 and failed[0]["error"].startswith("Error: process ")
        assert failed[1]["error"] == f"Error: process {pid} is not running"
        assert [e["event"] for e in events].count("shell_note") == 5
    finally:
        agent.docker_manager.close()
        live.remove(force=True)


def test_shell_notes_off_without_container_or_workdir(tmp_path: Path) -> None:
    """A dead container or the root workdir disables the notes without disturbing the run."""
    # Only a reachable daemon can report the container as gone; when the
    # daemon itself is down the liveness check treats that as a transient
    # hiccup and lets the trial go on (see ``ContainerHarness.container_alive``).
    daemon_up = _docker_client() is not None
    for workdir in ("/app", "/"):
        config = tmp_path / f"config-{len(workdir)}.json"
        config.write_text(json.dumps({
            "container": "no-such-container", "workdir": workdir, "prompt": "p", "model": MODEL,
            "trajectory": str(tmp_path / "trajectory.jsonl"),
        }))
        harness = coding_sea.ContainerHarness(str(config))
        assert harness.prompt() == "p"
        assert harness.on_tool_call("Bash", {"command": "nohup sleep 5 &"}) == ALLOW
        result = {"role": "tool", "content": "ran"}
        # the liveness check is what ends the trial; the notes must not raise first
        if daemon_up:
            with pytest.raises(BudgetExceededError):
                harness.on_llm_call([result])
        else:
            assert harness.on_llm_call([result]) == [result]
        assert result["content"] == "ran" and harness.file_baseline is None
        assert harness.file_snapshot() is None


def test_a_failed_file_listing_is_not_an_empty_tree(tmp_path: Path) -> None:
    """A file listing whose ``find`` failed is unknown, not a workdir without files.

    The listing is a pipeline, and a pipeline's status is its last
    command's: a workdir that does not exist read as an empty tree, the
    baseline after which every file was "created".  Only a directory
    without files lists as empty; a failed first listing leaves the
    baseline unknown, also once the workdir is there.
    """
    live = _live_container("python:3.11-slim", "mkdir -p /app/empty")
    if live is None:
        pytest.skip("Docker is not available")
    try:
        harnesses: list[coding_sea.ContainerHarness] = []
        for workdir in ("/app/missing", "/app/empty"):
            config = tmp_path / f"config-{len(harnesses)}.json"
            config.write_text(json.dumps({
                "container": live.id, "workdir": workdir, "prompt": "p", "model": MODEL,
                "trajectory": str(tmp_path / "trajectory.jsonl"),
            }))
            harnesses.append(coding_sea.ContainerHarness(str(config)))
            harnesses[-1].on_llm_call([])
        missing, empty = harnesses
        assert (missing.file_snapshot(), missing.file_baseline) == (None, None)
        assert (empty.file_snapshot(), empty.file_baseline) == ({}, {})
        made = live.exec_run(["sh", "-c", "mkdir /app/missing && touch /app/missing/a"])
        assert made.exit_code == 0 and set(missing.file_snapshot() or {}) == {"/app/missing/a"}
        missing.on_llm_call([{"role": "tool", "content": "x"}])
        assert missing.file_baseline is None
        assert missing.changed_files_report(missing.file_snapshot()) == "(no file tracking)"
        # A name with a newline in it listed as two records, of which the second was
        # dropped, and a rename between two such names as no change: such a tree is
        # not tracked.  The other characters ``str.splitlines`` breaks at are the name's.
        assert live.exec_run(["touch", "/app/empty/p\nx"]).exit_code == 0
        assert empty.file_snapshot() is None
        assert live.exec_run(["mv", "/app/empty/p\nx", "/app/empty/p\x0bx y"]).exit_code == 0
        assert set(empty.file_snapshot() or {}) == {"/app/empty/p\x0bx y"}
        # Nor is one with a name that is not UTF-8: p\xff and p\xfe both read as
        # p\ufffd, and a rename between two such names as no change.
        assert live.exec_run(["sh", "-c", "touch \"/app/empty/$(printf 'p\\377')\""]).exit_code == 0
        assert empty.file_snapshot() is None
    finally:
        live.remove(force=True)


def _first_docker_client(start: threading.Barrier, clients: list[Any]) -> None:
    """Ask for the process-wide Docker client once every thread is ready (a thread's body).

    A thread whose peers never all arrive (one was not started, the test
    gave up) asks for nothing: the barrier is broken, by its own timeout
    or by the test.
    """
    with contextlib.suppress(threading.BrokenBarrierError):
        start.wait()
        clients.append(coding_sea._docker_client())


def test_simultaneous_first_users_share_one_docker_client() -> None:
    """Trials that need the process-wide Docker client at the same moment get one client.

    Sixteen threads ask at once while none exists yet: building one takes a
    round trip to the daemon, during which each of them used to build, and
    one of them to publish, its own.  The threads are daemons and every
    wait is bounded, so a thread that cannot start, or a first use that
    deadlocks, fails the test instead of holding pytest open.
    """
    if _docker_client() is None:
        pytest.skip("Docker is not available")
    saved, coding_sea._DOCKER_CLIENT = coding_sea._DOCKER_CLIENT, None
    start = threading.Barrier(16, timeout=60)
    clients: list[Any] = []
    threads = [threading.Thread(target=_first_docker_client, args=(start, clients), daemon=True)
               for _ in range(16)]
    try:
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 120
        for thread in threads:
            thread.join(max(deadline - time.monotonic(), 0))
        assert not any(thread.is_alive() for thread in threads), "a first user got no client"
        assert len(clients) == 16 and {id(client) for client in clients} == {id(clients[0])}
        assert coding_sea._docker_client() is clients[0]
    finally:
        start.abort()  # threads still waiting for a peer that was never started end now
        for client in {id(client): client for client in clients}.values():
            client.close()
        coding_sea._DOCKER_CLIENT = saved
