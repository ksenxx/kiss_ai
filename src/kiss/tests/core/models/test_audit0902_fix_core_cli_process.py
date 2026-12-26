# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-02 fix round (core-models): three ``_CLIProcess`` /
``_cli_turn`` defects found by the read-only review.

Every test drives a REAL stand-in ``claude`` executable (a Python script
installed on ``PATH``) through the adapter's own locator, real pipes and
real threads — nothing is mocked.

* **#4 — abandoned writer thread + stdin fd.**  The stdin writer used a
  blocking buffered ``write()``.  A grandchild that inherited the prompt
  pipe kept the writer parked inside ``write(2)`` holding the buffer
  lock, so ``close()`` skipped the pipe and both the thread and the fd
  lived as long as the grandchild.  The writer is now a cancellable
  non-blocking ``select`` + ``os.write`` loop that ``close()`` cancels,
  joins, and then closes stdin deterministically.
* **#7 — Stop ignored after stdout EOF.**  ``wait_for_exit()`` blocked in
  one ``proc.wait()`` for up to 10 s without polling the stop signal, so
  a Stop pressed while a lingering CLI wound down was ignored and the
  turn returned success.
* **#8 — thinking left open on an ordinary exception.**  ``_cli_turn``
  closed an open thinking bracket only for the deadline and Stop; a
  parser error (here a valid JSON *array* line, which the event iterator
  ``.get()``s) left ``_thinking_open=True`` and the retried turn's text
  was rendered as reasoning.
"""

from __future__ import annotations

import os
import signal
import sys
import textwrap
import threading
import time
from functools import partial
from pathlib import Path

import pytest

from kiss.core import stop_signal
from kiss.core.kiss_error import KISSError
from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.model import _CLIProcess
from kiss.tests.conftest import wait_for
from kiss.tests.core.models.cli_stand_ins import (
    BIG_PROMPT,
    claude_grandchild_holds_stdin,
    ended,
    release_grandchild,
    running,
    spawn_grandchild,
    writer_threads,
)
from kiss.tests.core.models.test_cli_subprocess_lifecycle import install_cli
from kiss.tests.server.pause import Pause

# The grandchildren live far longer than any bound in the supervisor (until
# the test releases them): only a deterministic cancel can bring the
# writer back while they hold the prompt pipe.
_TURN_TIMEOUT = 30


def _reads_stderr(frame_locals: dict) -> bool:
    """Match the reader of a supervisor's stderr: a *matching* of :class:`Pause`."""
    return frame_locals["pipe"] is frame_locals["self"]._proc.stderr


def _lingers_after_closing_stdout(eof_marker: Path) -> str:
    """Stand-in body: full reply, close fd 1, announce it, then linger."""
    return f"""
    import json
    import os
    import sys
    import time

    sys.stdin.read()
    print(json.dumps({{"type": "assistant",
                       "message": {{"id": "m1",
                                    "content": [{{"type": "text", "text": "DONE"}}]}}}}),
          flush=True)
    print(json.dumps({{"type": "result", "result": "DONE",
                       "usage": {{"input_tokens": 10, "output_tokens": 5}}}}),
          flush=True)
    sys.stdout.flush()
    os.close(1)
    with open({str(eof_marker)!r}, "w") as f:
        f.write("eof")
    time.sleep(60)
    """


def _thinking_then_bad_event_then_ok(counter: Path) -> str:
    """Stand-in body: first run opens thinking then emits a malformed event; later runs reply."""
    return f"""
    import json
    import os
    import sys

    sys.stdin.read()
    counter = {str(counter)!r}
    runs = int(open(counter).read()) if os.path.exists(counter) else 0
    with open(counter, "w") as f:
        f.write(str(runs + 1))
    if runs == 0:
        print(json.dumps({{"type": "content_block_start",
                           "content_block": {{"type": "thinking"}}}}), flush=True)
        print(json.dumps({{"type": "content_block_delta",
                           "delta": {{"type": "thinking_delta",
                                      "thinking": "let me think"}}}}), flush=True)
        # An event whose delta is not an object: the parser calls .get() on it
        # (a line that is no event object at all is skipped as noise).
        print(json.dumps({{"type": "content_block_delta", "delta": "oops"}}), flush=True)
        sys.exit(0)
    print(json.dumps({{"type": "assistant",
                       "message": {{"id": "m2",
                                    "content": [{{"type": "text", "text": "hello"}}]}}}}),
          flush=True)
    print(json.dumps({{"type": "result", "result": "hello",
                       "usage": {{"input_tokens": 10, "output_tokens": 5}}}}),
          flush=True)
    """


class TestWriterIsCancelledAndStdinReleased:
    """Review #4: ``close()`` joins the writer and closes stdin, grandchild or not."""

    def test_supervisor_close_reclaims_writer_and_stdin(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "grandchild.pid"
        script = tmp_path / "child.py"
        script.write_text(claude_grandchild_holds_stdin(pid_file))
        assert not writer_threads()
        try:
            started = time.monotonic()
            with _CLIProcess([sys.executable, str(script)], "probe", _TURN_TIMEOUT) as proc:
                proc.send_prompt(BIG_PROMPT)
                lines = list(proc.lines())
                proc.raise_for_exit()
                assert any('"DONE"' in line for line in lines)
            elapsed = time.monotonic() - started

            writer = proc._writer
            assert writer is not None
            assert not writer.is_alive(), "close() left the stdin writer parked in write(2)"
            assert proc._proc.stdin is not None and proc._proc.stdin.closed, (
                "close() left the prompt pipe open for the grandchild's lifetime"
            )
            assert proc._proc.stdout is not None and proc._proc.stdout.closed
            assert proc._proc.stderr is not None and proc._proc.stderr.closed
            assert not writer_threads()
            assert elapsed < _TURN_TIMEOUT / 2, f"turn took {elapsed:.1f}s"
            assert pid_file.exists(), "the stand-in never recorded its grandchild"
            grandchild = int(pid_file.read_text())
            if os.name == "nt":
                # No session to escape to: the grandchild is killed with the job.
                assert wait_for(partial(ended, grandchild), 10.0), (
                    f"grandchild {grandchild} survived close()"
                )
            else:
                # The grandchild still runs: only cancellation could have freed us.
                assert running(grandchild)
        finally:
            release_grandchild(pid_file)

    def test_adapter_generate_leaves_no_writer_behind(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid_file = tmp_path / "grandchild.pid"
        install_cli(tmp_path, monkeypatch, "claude", claude_grandchild_holds_stdin(pid_file))
        model = ClaudeCodeModel("cc/opus", model_config={"timeout": _TURN_TIMEOUT})
        model.initialize(BIG_PROMPT)
        try:
            for _ in range(3):
                content, _response = model.generate()
                assert content == "DONE"
                assert not writer_threads(), "generate() returned with a live stdin writer"
                release_grandchild(pid_file)  # and clear its markers for the next turn's
        finally:
            release_grandchild(pid_file)


class _StopOnFirstPoll:
    """A ``caller_error`` poll that, once armed, presses Stop the first time it runs; no error.

    The supervisor polls it right after its own stop check, so armed just
    before ``raise_for_exit`` it presses Stop inside the exit wait, after
    the wait's first look found none.
    """

    def __init__(self, stop: threading.Event) -> None:
        self.stop = stop
        self.armed = False
        self.pressed = False

    def __call__(self) -> None:
        if self.armed and not self.pressed:
            self.pressed = True
            self.stop.set()


def _marker_or_cancel(marker: Path, cancel: threading.Event) -> bool:
    """Whether *marker* exists or the wait for it was cancelled."""
    return marker.exists() or cancel.is_set()


def _press_stop_on(marker: Path, stop: threading.Event, cancel: threading.Event) -> None:
    """Press *stop* once *marker* exists; give up when *cancel* is set or after 20 s."""
    wait_for(partial(_marker_or_cancel, marker, cancel), 20.0)
    if marker.exists():
        stop.set()


class TestStopIsHonouredAfterStdoutEof:
    """Review #7: a Stop during the post-EOF exit wait raises promptly."""

    def test_raise_for_exit_raises_when_stop_is_already_set(self, tmp_path: Path) -> None:
        eof_marker = tmp_path / "eof"
        script = tmp_path / "child.py"
        script.write_text(textwrap.dedent(_lingers_after_closing_stdout(eof_marker)))
        stop = threading.Event()
        stop_signal.set_thread_stop_event(stop)
        try:
            with _CLIProcess([sys.executable, str(script)], "probe", _TURN_TIMEOUT) as proc:
                proc.send_prompt("hi")
                lines = list(proc.lines())  # returns at EOF; the child is still alive
                assert any('"DONE"' in line for line in lines)
                assert proc._proc.poll() is None
                stop.set()
                started = time.monotonic()
                with pytest.raises(KeyboardInterrupt):
                    proc.raise_for_exit()
                assert time.monotonic() - started < 3.0
        finally:
            stop_signal.set_thread_stop_event(None)

    def test_raise_for_exit_notices_stop_set_mid_wait(self, tmp_path: Path) -> None:
        eof_marker = tmp_path / "eof"
        script = tmp_path / "child.py"
        script.write_text(textwrap.dedent(_lingers_after_closing_stdout(eof_marker)))
        stop = threading.Event()
        stop_signal.set_thread_stop_event(stop)
        press = _StopOnFirstPoll(stop)
        try:
            with _CLIProcess(
                [sys.executable, str(script)], "probe", _TURN_TIMEOUT, caller_error=press
            ) as proc:
                proc.send_prompt("hi")
                list(proc.lines())
                assert proc._proc.poll() is None
                press.armed = True  # the exit wait's first poll presses Stop
                started = time.monotonic()
                with pytest.raises(KeyboardInterrupt):
                    proc.raise_for_exit()
                # The unfixed wait blocks for the full 10 s exit grace.
                assert time.monotonic() - started < 5.0
                assert press.pressed
        finally:
            stop_signal.set_thread_stop_event(None)

    def test_adapter_generate_does_not_return_success_after_stop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eof_marker = tmp_path / "eof"
        install_cli(tmp_path, monkeypatch, "claude", _lingers_after_closing_stdout(eof_marker))
        model = ClaudeCodeModel("cc/opus", model_config={"timeout": _TURN_TIMEOUT})
        model.initialize("hi")
        stop, cancel = threading.Event(), threading.Event()
        stop_signal.set_thread_stop_event(stop)
        presser = threading.Thread(
            target=_press_stop_on, args=(eof_marker, stop, cancel), daemon=True
        )
        try:
            presser.start()
            with pytest.raises(KeyboardInterrupt):
                model.generate()
            assert eof_marker.exists(), "Stop was pressed before the child closed stdout"
            assert all(m["role"] != "assistant" for m in model.conversation)
        finally:
            cancel.set()
            stop_signal.set_thread_stop_event(None)
            if presser.is_alive():  # a failed or interrupted start leaves nothing to join
                presser.join(30)


class TestThinkingIsClosedOnAnyTurnException:
    """Review #8: an ordinary exception inside the turn closes the bracket."""

    def test_retry_after_parser_error_is_not_rendered_as_thinking(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        counter = tmp_path / "runs"
        install_cli(tmp_path, monkeypatch, "claude", _thinking_then_bad_event_then_ok(counter))
        thinking_events: list[bool] = []
        tokens: list[tuple[bool, str]] = []
        open_state = [False]

        def on_thinking(is_start: bool) -> None:
            open_state[0] = is_start
            thinking_events.append(is_start)

        def on_token(token: str) -> None:
            tokens.append((open_state[0], token))

        model = ClaudeCodeModel(
            "cc/opus",
            model_config={"timeout": _TURN_TIMEOUT},
            token_callback=on_token,
            thinking_callback=on_thinking,
        )
        model.initialize("hi")

        with pytest.raises(AttributeError):
            model.generate()
        assert thinking_events == [True, False], (
            f"thinking bracket not closed after the failed turn: {thinking_events}"
        )

        content, _response = model.generate()  # KISSAgent's retry
        assert content == "hello"
        assert counter.read_text() == "2"
        assert thinking_events == [True, False], thinking_events
        assert (False, "hello") in tokens, f"retry text rendered as reasoning: {tokens}"


_SLOW_READER_ECHOES_LENGTH = """
    import json
    import sys
    import time

    # Start reading only after the writer has filled the pipe and been
    # polled at least once, so the prompt arrives as many partial writes.
    time.sleep(0.5)
    data = sys.stdin.buffer.read()
    print(json.dumps({"type": "assistant",
                      "message": {"id": "m1",
                                  "content": [{"type": "text",
                                               "text": str(len(data))}]}}),
          flush=True)
    print(json.dumps({"type": "result", "result": str(len(data)),
                      "usage": {"input_tokens": 10, "output_tokens": 5}}),
          flush=True)
"""

_CLOSES_STDIN_WITHOUT_READING = """
    import json
    import os
    import sys
    import time

    # Fill the pipe first (the writer blocks), then drop the read end: the
    # next write fails with EPIPE while we are still alive.
    time.sleep(0.3)
    os.close(0)
    time.sleep(0.3)
    print(json.dumps({"type": "assistant",
                      "message": {"id": "m1",
                                  "content": [{"type": "text", "text": "DONE"}]}}),
          flush=True)
    print(json.dumps({"type": "result", "result": "DONE",
                      "usage": {"input_tokens": 10, "output_tokens": 5}}),
          flush=True)
"""


def _grandchild_writes_on(pid_file: Path, stream: str, escapes_group: bool, pause: float) -> str:
    """Stand-in body: spawn a grandchild that writes on the inherited *stream*, reply, fail.

    The grandchild writes a line every *pause* seconds (0: as fast as
    the pipe takes them) for as long as it lives, and names itself in
    *pid_file* before it writes.  With *escapes_group* it starts its own
    session, so the process-group signals of ``close()`` do not reach it.
    It stops writing once the test releases it (:func:`release_grandchild`),
    or when a write fails because every reader of the pipe is gone.
    """
    fd = {"stdout": 1, "stderr": 2}[stream]
    other = {"stdout": "stderr", "stderr": "stdout"}[stream]
    body = f"""
        os.write({fd}, b"noise\\n")
        while not released():
            os.write({fd}, (b"x" * 255 + b"\\n") * 64)
            time.sleep({pause})
    """
    spawn = spawn_grandchild(
        pid_file,
        f"stdin=subprocess.DEVNULL, {other}=subprocess.DEVNULL, "
        f"start_new_session={escapes_group!r}",
        body=body,
    )
    return spawn + textwrap.dedent("""
        sys.stdin.read()
        print('{"type": "result", "result": "DONE"}', flush=True)
        sys.exit(7)
    """)


def _reads_stdin_once_told(go: Path, received: Path) -> str:
    """Child source: wait for *go* to exist, read stdin to EOF, record its size in *received*."""
    part = f"{received}.part"
    return textwrap.dedent(f"""
        import os, sys, time
        while not os.path.exists({str(go)!r}):
            time.sleep(0.01)
        size = len(sys.stdin.buffer.read())
        with open({part!r}, "w") as f:
            f.write(str(size))
        os.replace({part!r}, {str(received)!r})
    """)


class _CallerHeldPastTheDeadline:
    """A ``caller_error`` poll that holds the caller once, past the deadline; it reports no error.

    It stands for a caller kept off the CPU between its deadline check
    and its look at the writer: it returns once the deadline is well
    past, the child was told to read and has read its stdin to EOF, and
    the writer thread is gone.
    """

    def __init__(self, go: Path, received: Path) -> None:
        self.go = go
        self.received = received
        self.deadline: float | None = None  # set once the supervisor is built

    def __call__(self) -> None:
        if self.deadline is None:
            return
        deadline, self.deadline = self.deadline, None
        # Past the deadline by more than the writer's poll: a writer with
        # a clock of its own has given up by then.
        time.sleep(max(deadline - time.monotonic(), 0.0) + 0.3)
        self.go.touch()
        limit = time.monotonic() + 30
        while (not self.received.exists() or writer_threads()) and time.monotonic() < limit:
            time.sleep(0.01)


class TestNonBlockingWriterDeliversThePrompt:
    """The rewritten writer must still deliver every byte, in every ending."""

    def test_slow_reader_receives_the_whole_prompt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Partial non-blocking writes are reassembled by the child into the
        complete prompt; ``send_prompt`` keeps polling while the writer is
        still busy and the child is alive."""
        install_cli(tmp_path, monkeypatch, "claude", _SLOW_READER_ECHOES_LENGTH)
        model = ClaudeCodeModel("cc/opus", model_config={"timeout": _TURN_TIMEOUT})
        model.initialize(BIG_PROMPT)
        content, _response = model.generate()
        # The adapter wraps the prompt in its own framing, so the child sees
        # at least the prompt itself.
        assert int(content) >= len(BIG_PROMPT.encode("utf-8"))
        assert not writer_threads()

    def test_child_that_drops_stdin_while_alive_is_not_a_crash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An ``EPIPE`` on the prompt pipe (child closed fd 0 but is still
        running) ends the write quietly; the reply is still returned."""
        install_cli(tmp_path, monkeypatch, "claude", _CLOSES_STDIN_WITHOUT_READING)
        model = ClaudeCodeModel("cc/opus", model_config={"timeout": _TURN_TIMEOUT})
        model.initialize(BIG_PROMPT)
        content, _response = model.generate()
        assert content == "DONE"
        assert not writer_threads()

    def test_a_prompt_counts_as_sent_only_when_the_child_got_all_of_it(
        self, tmp_path: Path
    ) -> None:
        """Only the caller ends a write at the deadline.  The writer used to give up at the
        deadline by itself and close stdin; a caller that looked a moment later found the
        writer finished, took the prompt for sent, and the child answered its first 64 KiB."""
        go, received = tmp_path / "go", tmp_path / "received"
        held = _CallerHeldPastTheDeadline(go, received)
        timeout = 2.0
        child = [sys.executable, "-c", _reads_stdin_once_told(go, received)]
        with _CLIProcess(child, "held-caller", timeout, caller_error=held) as proc:
            held.deadline = time.monotonic() + timeout
            proc.send_prompt(BIG_PROMPT)
        assert int(received.read_text()) == len(BIG_PROMPT)

    @pytest.mark.parametrize(
        ("stream", "escapes_group", "pause"),
        [
            ("stdout", False, 0.01),
            ("stdout", True, 0.01),
            ("stderr", False, 0.01),
            ("stderr", True, 0.01),
            ("stdout", True, 0),
        ],
        ids=["stdout-in-group", "stdout-own-session", "stderr-in-group", "stderr-own-session",
             "stdout-never-empty"],
    )  # fmt: skip
    def test_output_of_a_grandchild_ends_with_the_child(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        stream: str,
        escapes_group: bool,
        pause: float,
    ) -> None:
        """The child's output ends when the child does, whoever still holds its pipes.

        A grandchild that inherited stdout and went on writing kept the
        turn of a child that had failed in the parser, every line a new
        lease of the silence deadline; one in a session of its own, which
        the group kill does not reach, kept its reader, the reader's
        thread and the pipe after ``close()``, where its output piled up
        unread.  The readers now end with the child: the failure is
        reported, and every pipe and thread released, while the
        grandchild still writes (as fast as the pipe takes it, too).
        """
        if escapes_group and os.name == "nt":
            pytest.skip("Windows ignores start_new_session: no grandchild leaves the Job Object")
        pid_file = tmp_path / "grandchild.pid"
        script = tmp_path / "child.py"
        body = _grandchild_writes_on(pid_file, stream, escapes_group, pause)
        script.write_text(textwrap.dedent(body))
        supervisors: list[_CLIProcess] = []
        replies: list[str] = []
        failures: list[KISSError] = []

        def turn() -> None:
            try:
                with _CLIProcess([sys.executable, str(script)], "probe", _TURN_TIMEOUT) as proc:
                    supervisors.append(proc)
                    proc.send_prompt("hi")
                    replies.extend(line for line in proc.lines() if '"DONE"' in line)
                    proc.raise_for_exit()
            except KISSError as failure:
                failures.append(failure)

        worker = threading.Thread(target=turn, daemon=True)
        try:
            with caplog.at_level("WARNING", logger="kiss.core.models.model"):
                worker.start()
                worker.join(timeout=20)
                ended_with_the_child = not worker.is_alive()
        finally:
            release_grandchild(pid_file)  # EOF for a turn the grandchild still holds
            worker.join(timeout=30)
        assert ended_with_the_child, "the grandchild's output kept the turn alive"
        assert len(replies) == 1 and ["exit 7" in str(failure) for failure in failures] == [True]
        (proc,) = supervisors
        pipes = (proc._proc.stdin, proc._proc.stdout, proc._proc.stderr)
        assert [pipe is not None and pipe.closed for pipe in pipes] == [True] * 3
        assert [reader.is_alive() for reader in proc._readers] == [False, False]
        assert "attached to its pipe" not in caplog.text

    def test_a_reader_held_past_the_teardown_closes_its_pipe(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A pipe left to a reader that outlasted ``close()`` is closed when the reader ends.

        ``close()`` leaves the pipe of a reader still alive after the
        grace to that reader and does not come back, so the descriptor
        stayed open once the reader had ended.
        """
        script = tmp_path / "child.py"
        script.write_text("import sys\nsys.stdin.read()\nsys.stderr.write('boom')\nsys.exit(7)\n")
        with Pause(_CLIProcess._read_output.__code__, _reads_stderr) as pause:
            proc = _CLIProcess([sys.executable, str(script)], "probe", _TURN_TIMEOUT)
            try:
                assert pause.paused.wait(10)
                proc.send_prompt("hi")
                assert list(proc.lines()) == []
                with caplog.at_level("WARNING", logger="kiss.core.models.model"):
                    proc.close()
                stderr = proc._proc.stderr
                assert stderr is not None and not stderr.closed
                assert "left cli-stderr-drain attached to its pipe" in caplog.text
            finally:  # a failed step must not leave the child or the held reader behind
                pause.release()
                proc.close()
                proc._readers[1].join(timeout=10)
        assert not proc._readers[1].is_alive() and not pause.expired
        assert stderr.closed and proc._stderr_chunks == ["boom", ""]
        assert proc._proc.returncode == 7

    def test_output_is_split_into_lines_as_a_text_pipe_splits_it(self) -> None:
        """The lines are those of a text-mode pipe, however the bytes arrive.

        Every line ending is a ``\\n`` (also one whose ``\\r`` and ``\\n``
        arrive apart), a character split between two reads is decoded
        whole, an undecodable byte is replaced, a line received in pieces
        is one line, and the last line needs no ending.
        """
        pieces = [b"one\r", b"\ntwo\rthr", b"ee\n\n\xe2\x82", b"\xac \xff ", b"four"]
        child = textwrap.dedent(f"""
            import os, time
            for piece in {pieces!r}:
                os.write(1, piece)
                time.sleep(0.2)
        """)
        with _CLIProcess([sys.executable, "-c", child], "probe", _TURN_TIMEOUT) as proc:
            lines = list(proc.lines())
            proc.raise_for_exit()
        assert lines == ["one\n", "two\n", "three\n", "\n", "\u20ac \ufffd four"]


@pytest.mark.skipif(os.name == "nt", reason="a Popen handle keeps a Windows pid reserved")
@pytest.mark.parametrize(
    ("ending", "status"),
    [
        ("sys.exit(0)", 0),
        ("os.kill(os.getpid(), signal.SIGTERM)", -signal.SIGTERM),
    ],
    ids=["clean-exit", "killed-by-signal"],
)
def test_child_is_reaped_only_after_close_signalled_its_group(
    tmp_path: Path, ending: str, status: int
) -> None:
    """The exit status is read without reaping; ``close()``'s group kill comes first.

    ``close()`` signals the child's process group (SIGTERM, then SIGKILL
    for grandchildren that ignored it) by the child's pid, which the
    kernel keeps reserved as the group id only while the child is a
    zombie or a member lives: a child reaped by ``wait_for_exit`` (or by
    the prompt writer's poll) leaves a group id that any later session
    leader may inherit, and the SIGKILL would hit that stranger's group.
    So the status is observed with ``waitid(WNOWAIT)`` and the one reap
    happens in ``close()`` after the last signal.
    """
    script = tmp_path / "child.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os, signal, sys
            print('{{"type": "result", "result": "DONE"}}', flush=True)
            {ending}
            """
        )
    )
    with _CLIProcess([sys.executable, str(script)], "probe", _TURN_TIMEOUT) as proc:
        proc.send_prompt("hi")
        assert any('"DONE"' in line for line in proc.lines())
        assert proc.wait_for_exit() == status
        pid = proc._proc.pid
        zombie = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        assert zombie is not None and zombie.si_pid == pid, "the child was reaped before close()"
        if status == 0:
            proc.raise_for_exit()
        else:
            with pytest.raises(KISSError, match=f"exit {status}"):
                proc.raise_for_exit()
    assert proc._proc.returncode == status
    with pytest.raises(ChildProcessError):  # reaped: no child of that pid is left
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
