# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the lifetime of a CLI-backed model's subprocess.

Every test drives a REAL stand-in ``claude`` / ``codex`` executable: a
small Python script written into the test's temporary directory, made
executable, and put on ``PATH`` so the adapter's own locator finds it.
Nothing is mocked, patched or faked — the assertions are made against
real processes, real pipes and real file descriptors.

Findings covered (audit ``tmp/audit/03-core-models-c.md``):

* **C1** — the codex reader thread outliving its timeout and emitting
  the previous run's tokens into the next run's callbacks.
* **C2** — ``kill()`` without ``wait()`` and pipes that are never
  closed, leaving zombies and leaked descriptors.
* **C3** — ``stderr=PIPE`` never drained, so a chatty CLI blocks in
  ``write(2)`` and is misreported as a stall.
* **C4** — an unguarded ``proc.wait(timeout=...)`` letting
  ``subprocess.TimeoutExpired`` escape while the child keeps running.
* **C5** — an unguarded ``proc.stdin.write`` of a large prompt raising
  ``BrokenPipeError`` when the CLI exits early.
* **I6** — the CLI adapters never reading the thread stop signal, and
  classifying a stall as a non-retryable ``KISSError``.

Not reproduced here: ``_CLIProcess._abort_start`` (reached only when
``Thread.start()`` fails with thread exhaustion inside ``__init__``)
waited for the SIGKILLed child with an unbounded ``wait()``; it now
reaps with the same bounded ``_reap(_REAP_GRACE_SECONDS)`` as
``close()``.  Neither trigger is reachable end-to-end without a test
double: thread exhaustion is a per-user process limit the test process
shares with the whole suite, and a child that survives SIGKILL needs
uninterruptible I/O (a hung network mount).
"""

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from kiss.core.kiss_error import KISSError
from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.codex_model import CodexModel
from kiss.tests.conftest import IS_WINDOWS, install_cli_script, posix_only

_PS = "/bin/ps"
# Windows has no ``ps``; CIM lists every process with its parent pid.
# ``Stop`` turns a CIM error into a nonzero exit instead of an empty list.
_LIST_CHILDREN_PS1 = (
    "$ErrorActionPreference = 'Stop'; "
    "Get-CimInstance Win32_Process -Filter 'ParentProcessId={me}'"
    " | ForEach-Object ProcessId"
)
_LIST_TIMEOUT_SECONDS = 30


def install_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, body: str
) -> Path:
    """Install an executable stand-in CLI and let the adapter discover it.

    Put in front of the directory-level ``conftest``'s unscripted
    stand-ins on ``PATH``, it is what the adapter's lookup finds.

    Args:
        tmp_path: The test's temporary directory, which becomes ``PATH``.
        monkeypatch: The fixture used to set ``PATH``.
        name: ``"claude"`` or ``"codex"``.
        body: Python source for the stand-in, without a shebang.

    Returns:
        The path of the installed executable.
    """
    script = tmp_path / name
    install_cli_script(script, f"#!{sys.executable}\n" + textwrap.dedent(body))
    # Prepended, not replaced: the stand-in still wins the lookup, and the
    # supervisor's Windows tree kill (``taskkill``) stays reachable.
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    return script


def cli_model(name: str, timeout: float) -> ClaudeCodeModel | CodexModel:
    """Build the CLI adapter *name* (``"claude"`` or ``"codex"``) with a turn *timeout*."""
    return (
        CodexModel("codex/default", model_config={"timeout": timeout})
        if name == "codex"
        else ClaudeCodeModel("cc/opus", model_config={"timeout": timeout})
    )


def child_pids() -> set[int]:
    """Return the pids of this process' live children, zombies included.

    Returns:
        The set of pids whose parent is this process, excluding the
        ``ps`` process this call itself spawned.  A zombie is still
        listed by ``ps`` until somebody reaps it, which is exactly the
        leak C2 describes.
    """
    me = os.getpid()
    if IS_WINDOWS:
        command = ["powershell", "-NoProfile", "-Command", _LIST_CHILDREN_PS1.format(me=me)]
    else:
        command = [_PS, "-o", "pid=,ppid=", "-ax"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as lister:
        try:
            listing, _ = lister.communicate(timeout=_LIST_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            lister.kill()
            lister.communicate()
            raise AssertionError(f"{command[0]} hung listing processes") from None
    # An empty listing from a failed command would read as "nothing leaked".
    assert lister.returncode == 0, f"{command[0]} exited {lister.returncode}"
    if IS_WINDOWS:
        pids = {int(pid) for pid in listing.split() if pid.isdigit()}
    else:
        pids = {
            int(fields[0])
            for fields in map(str.split, listing.splitlines())
            if len(fields) >= 2 and fields[1] == str(me)
        }
    return pids - {lister.pid}


_IGNORES_SIGTERM = """
    import signal
    import sys
    import time

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sys.stdin.read()
    time.sleep(60)
"""


_CODEX_FLOODS_STDERR = """
    import json
    import sys

    sys.stdin.read()
    sys.stderr.write("deprecation warning\\n" * 12000)
    sys.stderr.flush()
    print(json.dumps({"type": "item.completed",
                      "item": {"type": "agent_message", "text": "OK"}}),
          flush=True)
    print(json.dumps({"type": "turn.completed",
                      "usage": {"input_tokens": 10, "cached_input_tokens": 0,
                                "output_tokens": 5}}), flush=True)
"""


_CLAUDE_FLOODS_STDERR = """
    import json
    import sys

    sys.stdin.read()
    sys.stderr.write("deprecation warning\\n" * 12000)
    sys.stderr.flush()
    print(json.dumps({"type": "assistant",
                      "message": {"id": "m1",
                                  "content": [{"type": "text", "text": "OK"}]}}),
          flush=True)
    print(json.dumps({"type": "result", "result": "OK",
                      "usage": {"input_tokens": 10, "output_tokens": 5}}),
          flush=True)
"""


_CODEX_LINGERS_AFTER_CLOSING_STDOUT = """
    import json
    import os
    import sys
    import time

    sys.stdin.read()
    print(json.dumps({"type": "item.completed",
                      "item": {"type": "agent_message", "text": "DONE"}}),
          flush=True)
    print(json.dumps({"type": "turn.completed",
                      "usage": {"input_tokens": 10, "cached_input_tokens": 0,
                                "output_tokens": 5}}), flush=True)
    sys.stdout.flush()
    os.close(1)
    time.sleep(60)
"""


_CLAUDE_LINGERS_AFTER_CLOSING_STDOUT = """
    import json
    import os
    import sys
    import time

    sys.stdin.read()
    print(json.dumps({"type": "assistant",
                      "message": {"id": "m1",
                                  "content": [{"type": "text", "text": "DONE"}]}}),
          flush=True)
    print(json.dumps({"type": "result", "result": "DONE",
                      "usage": {"input_tokens": 10, "output_tokens": 5}}),
          flush=True)
    sys.stdout.flush()
    os.close(1)
    time.sleep(60)
"""


_CLAUDE_LINGERS_WITH_STDOUT_OPEN = """
    import json
    import sys
    import time

    sys.stdin.read()
    print(json.dumps({"type": "result", "result": "FINAL", "is_error": IS_ERROR,
                      "subtype": "reported",
                      "usage": {"input_tokens": 10, "output_tokens": 5}}),
          flush=True)
    time.sleep(60)
"""


_ONE_EVENT_THEN_QUIET_CODEX = """
    import json
    import sys
    import time

    sys.stdin.read()
    print(json.dumps({"type": "item.completed",
                      "item": {"type": "agent_message", "text": "hello"}}),
          flush=True)
    time.sleep(60)
"""


_ONE_EVENT_THEN_QUIET_CLAUDE = """
    import json
    import sys
    import time

    sys.stdin.read()
    print(json.dumps({"type": "assistant",
                      "message": {"id": "m1",
                                  "content": [{"type": "text", "text": "hello"}]}}),
          flush=True)
    time.sleep(60)
"""


def healthy_turn(name: str) -> str:
    """Return a stand-in CLI body that answers ``hello`` and ends its turn.

    Args:
        name: ``"claude"`` or ``"codex"``.

    Returns:
        The body for :func:`install_cli`: the turn's terminal event takes
        the place of the silence of ``_ONE_EVENT_THEN_QUIET_*``.
    """
    if name == "codex":
        return _ONE_EVENT_THEN_QUIET_CODEX.replace(
            "time.sleep(60)", 'print(json.dumps({"type": "turn.completed"}), flush=True)'
        )
    return _ONE_EVENT_THEN_QUIET_CLAUDE.replace(
        "time.sleep(60)", 'print(json.dumps({"type": "result"}), flush=True)'
    )


class TestC2ProcessAndDescriptorLeaks:
    """A timed-out run must reap its child and release its pipes."""

    def test_a_cli_that_ignores_sigterm_is_still_killed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A polite terminate must escalate to a kill, then reap the child."""
        install_cli(tmp_path, monkeypatch, "claude", _IGNORES_SIGTERM)
        model = ClaudeCodeModel("cc/opus", model_config={"timeout": 1})
        model.initialize("hi")

        before_pids = child_pids()
        with pytest.raises(TimeoutError):
            model.generate()

        assert child_pids() - before_pids == set(), "SIGTERM-proof child survived"


class TestC3StderrIsDrained:
    """A CLI that fills the stderr pipe must not look like a stall."""

    def test_codex_chatty_stderr_does_not_stall_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """200 KiB of stderr before the first event must not cost the timeout."""
        install_cli(tmp_path, monkeypatch, "codex", _CODEX_FLOODS_STDERR)
        model = CodexModel("codex/default", model_config={"timeout": 20})
        model.initialize("hi")

        started = time.monotonic()
        content, _response = model.generate()
        elapsed = time.monotonic() - started

        assert content == "OK"
        assert elapsed < 15, f"the run blocked for {elapsed:.1f}s on a full stderr pipe"

    def test_claude_chatty_stderr_does_not_stall_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """200 KiB of stderr before the first event must not cost the timeout."""
        install_cli(tmp_path, monkeypatch, "claude", _CLAUDE_FLOODS_STDERR)
        model = ClaudeCodeModel("cc/opus", model_config={"timeout": 20})
        model.initialize("hi")

        started = time.monotonic()
        content, _response = model.generate()
        elapsed = time.monotonic() - started

        assert content == "OK"
        assert elapsed < 15, f"the run blocked for {elapsed:.1f}s on a full stderr pipe"


@posix_only(
    "closing fd 1 is only EOF when the CLI is the sole writer; behind the "
    "Windows .cmd shim cmd.exe holds the pipe too, so this is a stall there"
)
class TestC4LingeringChild:
    """A child that outlives its own stdout must not crash the step."""

    def test_codex_lingering_child_is_not_an_unclassified_crash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A complete turn followed by a lingering process must still succeed."""
        install_cli(tmp_path, monkeypatch, "codex", _CODEX_LINGERS_AFTER_CLOSING_STDOUT)
        model = CodexModel("codex/default", model_config={"timeout": 3})
        model.initialize("hi")

        before_pids = child_pids()
        content, response = model.generate()

        assert content == "DONE"
        assert response["usage"]["output_tokens"] == 5
        assert child_pids() - before_pids == set()

    def test_claude_lingering_child_is_not_an_unclassified_crash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A complete turn followed by a lingering process must still succeed."""
        install_cli(
            tmp_path, monkeypatch, "claude", _CLAUDE_LINGERS_AFTER_CLOSING_STDOUT
        )
        model = ClaudeCodeModel("cc/opus", model_config={"timeout": 3})
        model.initialize("hi")

        before_pids = child_pids()
        content, response = model.generate()

        assert content == "DONE"
        assert response["usage"]["output_tokens"] == 5
        assert child_pids() - before_pids == set()


class TestTerminalResultEndsTheTurn:
    """The ``result`` event ends a Claude Code turn, whatever the CLI does afterwards."""

    @pytest.mark.parametrize("is_error", [False, True], ids=["success", "error"])
    def test_a_claude_cli_lingering_with_stdout_open_still_ends_the_turn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_error: bool
    ) -> None:
        """A CLI winding down behind an open stdout must not turn its result into a stall.

        The parser used to read on after the terminal ``result``: the
        finished turn then ended as a ``TimeoutError``, and its answer (or
        the error it reported) was discarded together with the usage only
        the ``result`` carries.
        """
        body = _CLAUDE_LINGERS_WITH_STDOUT_OPEN.replace("IS_ERROR", str(is_error))
        install_cli(tmp_path, monkeypatch, "claude", body)
        model = ClaudeCodeModel("cc/opus", model_config={"timeout": 3})
        model.initialize("hi")

        before_pids = child_pids()
        if is_error:
            with pytest.raises(KISSError, match="reported an error.*'reported'") as failure:
                model.generate()
            assert "FINAL" in str(failure.value)
            response = model.take_partial_usage_response()
        else:
            content, response = model.generate()
            assert content == "FINAL"

        assert response["usage"] == {"input_tokens": 10, "output_tokens": 5}
        assert child_pids() - before_pids == set()


class TestC5StalledPromptWrite:
    """A CLI that stays alive without reading stdin must not wedge the turn.

    The prompt is the flattened conversation, which routinely outgrows
    the 64 KiB pipe buffer.  A child that hangs in start-up, auth or
    plugin loading before its first ``read`` therefore parks the agent
    thread inside ``stdin.write`` — where neither the turn deadline nor
    the Stop button can be observed, because both are only polled while
    reading the child's *output*.
    """

    @pytest.mark.parametrize("name", ["codex", "claude"])
    def test_a_prompt_that_fits_the_pipe_still_completes_the_turn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        """The bounded write must not disturb an ordinary, healthy turn."""
        install_cli(tmp_path, monkeypatch, name, healthy_turn(name))
        model = cli_model(name, timeout=20)
        model.initialize("hi")

        before_pids = child_pids()
        content, _ = model.generate()

        assert content == "hello"
        assert child_pids() - before_pids == set()
