# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for two CLI-supervisor defects found in the 2026-09-02 audit.

Every test drives a REAL stand-in ``claude`` / ``codex`` executable (a
Python script installed on ``PATH``) through the adapter's own locator,
real pipes and real threads — nothing is mocked.

* **Race / hang** — ``_CLIProcess`` guarded the stdout/stderr reader
  threads against a grandchild that inherits a pipe, but not the stdin
  *writer* thread.  A child that spawns a grandchild holding the prompt
  pipe open and then exits without reading the prompt left the writer
  parked inside ``write(2)`` (the prompt outgrows the 64 KiB pipe
  buffer) holding the ``BufferedWriter`` lock: ``send_prompt`` waited
  for the whole turn deadline although the child's reply was already
  complete, and ``close()`` then blocked in ``proc.stdin.close()`` for
  as long as the grandchild lived.  The fix round (review #4) made the
  writer cancellable, so after ``generate()`` returns no ``cli-stdin-write``
  thread is alive and the prompt pipe's descriptor is closed, however
  long the grandchild lives; the tests assert exactly that on the turn's
  own supervisor and are synchronised on the child's own events (the
  grandchild pid it records before replying) rather than on narrow
  wall-clock margins.
* **Inconsistency** — ``ClaudeCodeModel.generate`` accepted exit status
  ``-15`` (SIGTERM) as success while ``CodexModel`` did not, so a Claude
  CLI killed mid-turn returned its truncated text as a finished answer.
"""

import os
import sys
import textwrap
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.core.kiss_error import KISSError
from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.codex_model import CodexModel
from kiss.core.models.model import _CLIProcess
from kiss.tests.conftest import posix_only, wait_for
from kiss.tests.core.models.cli_stand_ins import (
    BIG_PROMPT,
    HOLDS_STDIN,
    claude_grandchild_holds_stdin,
    ended,
    release_grandchild,
    running,
    spawn_grandchild,
)
from kiss.tests.core.models.test_cli_subprocess_lifecycle import install_cli
from kiss.tests.server.pause import Pause

# The grandchild keeps the prompt pipe open until the test releases it
# (``GRANDCHILD_LIFETIME`` at most).  The turn deadline is shorter, so a
# supervisor that waits on the writer times the turn out instead of
# returning the child's finished reply; both are far longer than a
# healthy turn, so the elapsed-time bound below has a wide margin on a
# loaded host.
_TURN_TIMEOUT = 30
_HEALTHY_TURN_SECONDS = 10


_CODEX_DONE_REPLY = textwrap.dedent("""
    import json

    print(json.dumps({"type": "item.completed",
                      "item": {"type": "agent_message", "text": "DONE"}}),
          flush=True)
    print(json.dumps({"type": "turn.completed",
                      "usage": {"input_tokens": 10, "cached_input_tokens": 0,
                                "output_tokens": 5}}), flush=True)
""")


def _grandchild_holds_stdin(name: str, pid_file: Path) -> str:
    """Stand-in *name*: leave a grandchild holding the prompt pipe, reply ``DONE``, exit."""
    if name == "claude":
        return claude_grandchild_holds_stdin(pid_file)
    return spawn_grandchild(pid_file, HOLDS_STDIN) + _CODEX_DONE_REPLY


def _record_supervisor(supervisors: list[_CLIProcess], frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matching that records each supervisor entering ``close()``; holds none."""
    if not any(proc is frame_locals["self"] for proc in supervisors):
        supervisors.append(frame_locals["self"])
    return False


_CLAUDE_SIGTERMS_ITSELF = """
    import json
    import os
    import signal
    import sys

    sys.stdin.read()
    print(json.dumps({"type": "assistant",
                      "message": {"id": "m1",
                                  "content": [{"type": "text", "text": "partial"}]}}),
          flush=True)
    os.kill(os.getpid(), signal.SIGTERM)
"""

_CODEX_SIGTERMS_ITSELF = """
    import json
    import os
    import signal
    import sys

    sys.stdin.read()
    print(json.dumps({"type": "item.completed",
                      "item": {"type": "agent_message", "text": "partial"}}),
          flush=True)
    os.kill(os.getpid(), signal.SIGTERM)
"""


class TestWriterThreadDoesNotHoldTheTurnHostage:
    """A finished reply is returned even when nobody ever reads the prompt,
    and the supervisor leaves neither a writer thread nor a descriptor
    behind while the grandchild keeps the pipe open."""

    @pytest.mark.parametrize("name", ["claude", "codex"])
    def test_reply_is_returned_while_a_grandchild_holds_stdin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        """Run one turn; assert the reply, the bound, and the turn's own supervisor released."""
        pid_file = tmp_path / "grandchild.pid"
        install_cli(tmp_path, monkeypatch, name, _grandchild_holds_stdin(name, pid_file))
        model = (
            ClaudeCodeModel("cc/opus", model_config={"timeout": _TURN_TIMEOUT})
            if name == "claude"
            else CodexModel("codex/default", model_config={"timeout": _TURN_TIMEOUT})
        )
        model.initialize(BIG_PROMPT)
        supervisors: list[_CLIProcess] = []
        try:
            with Pause(_CLIProcess.close.__code__, partial(_record_supervisor, supervisors)):
                started = time.monotonic()
                content, _response = model.generate()
                elapsed = time.monotonic() - started

            assert content == "DONE"
            assert elapsed < _HEALTHY_TURN_SECONDS, (
                f"generate() took {elapsed:.1f}s: the supervisor waited on the "
                "stdin writer instead of returning the child's finished reply"
            )
            assert pid_file.exists(), "the stand-in never recorded its grandchild"
            grandchild = int(pid_file.read_text())
            if os.name == "nt":
                # No session to escape to: the grandchild is killed with the job.
                assert wait_for(partial(ended, grandchild), 10.0), (
                    f"grandchild {grandchild} survived the turn"
                )
            else:
                # Explicit child event: the grandchild was recorded before the
                # reply and is still running, so only cancellation can have
                # freed the writer.
                assert running(grandchild)
            (proc,) = supervisors
            assert proc._writer is not None and not proc._writer.is_alive(), (
                "generate() returned with the stdin writer still parked in write(2)"
            )
            pipes = (proc._proc.stdin, proc._proc.stdout, proc._proc.stderr)
            assert [pipe is not None and pipe.closed for pipe in pipes] == [True] * 3, (
                "the turn left a pipe of its child open"
            )
        finally:
            release_grandchild(pid_file)


class TestCloseBeforeAnyPromptWasSent:
    """A supervisor torn down before ``send_prompt`` still releases every pipe."""

    def test_close_without_a_writer_closes_all_three_pipes(self) -> None:
        proc = _CLIProcess([sys.executable, "-c", "pass"], "probe", 5.0)
        try:
            assert proc.wait_for_exit() == 0
        finally:
            proc.close()
        assert proc._proc.stdin is not None and proc._proc.stdin.closed
        assert proc._proc.stdout is not None and proc._proc.stdout.closed
        assert proc._proc.stderr is not None and proc._proc.stderr.closed


class TestOutputThatArrivedIsNotSilence:
    """The timeout bounds the child's silence, not the time the reader takes over a line."""

    def test_a_reader_slower_than_the_timeout_gets_the_queued_lines(self) -> None:
        child = "import sys; sys.stdin.read(); print('a\\nb\\nc')"
        received: list[str] = []
        with _CLIProcess([sys.executable, "-c", child], "probe", 3.0) as proc:
            proc.send_prompt("go")
            for line in proc.lines():
                received.append(line.strip())
                if len(received) == 1:
                    time.sleep(3.3)  # past the timeout; "b", "c" and the end are queued
        assert received == ["a", "b", "c"]


class TestACommandLineThatCannotBeSpawned:
    """Whatever ``Popen`` raises for the command line, the turn reports a start failure.

    ``Popen`` raises ``ValueError`` for arguments it cannot pass on (a NUL
    byte); only ``OSError`` was caught, so the constructor found no child
    and raised ``IndexError`` while the spawn thread's traceback went to
    stderr.
    """

    @pytest.mark.parametrize(
        "args",
        [["kiss-no-such-cli"], [sys.executable, "-c", "pass", "nul\0byte"]],
        ids=["missing-executable", "nul-in-argv"],
    )
    def test_the_failure_is_a_kiss_error_naming_the_cli(self, args: list[str]) -> None:
        with pytest.raises(KISSError, match="Failed to start probe"):
            _CLIProcess(args, "probe", 5.0)


@posix_only("death by signal is reported as a negative exit status")
class TestSigtermIsAFailureOnBothAdapters:
    """A CLI killed by SIGTERM mid-turn must not pass its partial text off as done."""

    def test_claude_killed_by_sigterm_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install_cli(tmp_path, monkeypatch, "claude", _CLAUDE_SIGTERMS_ITSELF)
        model = ClaudeCodeModel("cc/opus", model_config={"timeout": 20})
        model.initialize("hello")

        with pytest.raises(KISSError, match=r"exit -15"):
            model.generate()
        assert all(m["role"] != "assistant" for m in model.conversation)

    def test_codex_killed_by_sigterm_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install_cli(tmp_path, monkeypatch, "codex", _CODEX_SIGTERMS_ITSELF)
        model = CodexModel("codex/default", model_config={"timeout": 20})
        model.initialize("hello")

        with pytest.raises(KISSError, match=r"exit -15"):
            model.generate()
        assert all(m["role"] != "assistant" for m in model.conversation)
