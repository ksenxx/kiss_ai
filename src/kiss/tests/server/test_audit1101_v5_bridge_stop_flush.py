# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end: a stopped bridge-owned run keeps the Bash output it already accepted.

A run the printer bridge registered itself (no server task runner:
the ``/update`` and merge-conflict agents, standalone runs) is freed
by ``JsonPrinter.agent_task_finished`` from ``ChatSorcarAgent.run``'s
``finally``.  ``print(type="bash_stream")`` accepts a fragment that
arrives within 100 ms of the previous flush into a buffer a timer
flushes later; a Stop that lands before that timer unwinds the run,
and ``agent_task_finished`` used to unregister the state and clear
the buffer at once — nobody flushed the accepted text, and after the
unregister nothing could file it under the task anyway.  The runner
flushes a server-owned run's buffer before its terminal ``result``;
the bridge now flushes before it unregisters.

Real pieces throughout: ``ChatSorcarAgent.run`` under a ``JsonPrinter``
against a local streaming OpenAI-compatible endpoint that asks for one
``Bash`` call, the production ``Bash`` tool running a real shell
command, the run's real stop event (the one ``AgentServer._signal_stop``
sets), the real agent-state registry and the real sqlite event store.
The command copies a FIFO to its output and a trace of the run's own
thread feeds it one marked line at a time from the stop check of the
``Bash`` tool's wait, until the printer buffers one: a line that comes
100 ms or more after the last flush is flushed at once, so no single
line is sure to be buffered on a loaded machine.  The Stop is pressed
at the first stop check that finds a line accepted into the buffer,
and the timer's own flush is held from then until the transcript was
read: only the run's unwinding can have filed the line.
"""

from __future__ import annotations

import json
import os
import shlex
import threading
from pathlib import Path
from types import FrameType

import pytest

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.useful_tools import UsefulTools, _stop_requested
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    StreamingHandler,
    serve,
    tool_call_body,
)
from kiss.tests.agents.sorcar.test_audit1101r2_sorcar_a_append_mode import AppendWhen
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_audit_v5_json_printer_result import _on_timer

_LINES = 50
"""The marked lines offered at most: one in a row of 50 is buffered whatever the load."""


def _one_bash_call(command: str) -> list[bytes]:
    """The model's replies: one ``Bash`` call of *command*, then ``finish`` forever.

    The ``finish`` bounds a run the Stop never ended: the command is
    killed at its 30 s deadline, and the run then returns and fails the
    test on the missing ``KeyboardInterrupt`` instead of running the
    command over and over.  A deadline under the auto-detach grace: the
    command runs in the foreground and streams line by line (the detach
    path polls its log every 0.2 s, one piece per poll).
    """
    bash = {"command": command, "description": "stream marked lines", "timeout_seconds": 30}
    finish = {"success": True, "is_continue": False, "summary_in_html": "done"}
    return [
        tool_call_body("Bash", bash, prompt_tokens=1),
        tool_call_body("finish", finish, prompt_tokens=1),
    ]


def _persisted_output(task_id: str) -> str:
    """Return the ``system_output`` text persisted for *task_id*, in order."""
    persistence._flush_chat_events(task_id)
    rows = persistence._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq", (task_id,),
    ).fetchall()
    events = [json.loads(row[0]) for row in rows]
    return "".join(e.get("text", "") for e in events if e["type"] == "system_output")


class _MarkedLines:
    """Offers the run's command one marked line at a time until the printer buffers one.

    The run's own thread writes into the FIFO the command copies to its
    output, from the stop check of the ``Bash`` tool's wait
    (``_consume_stream`` makes one right after every line it printed,
    and every 0.2 s without one): the next line once the transcript
    holds every line offered so far (each of them was flushed at once,
    100 ms or more after the flush before it, and none is on its way),
    and none once a line is accepted into the buffer.  The Stop pressed
    at that check finds nothing more in the pipe, so the buffered line
    is left to the run's unwinding alone.

    Args:
        printer: The run's printer.
        agent: The run's agent.
        fifo: The writing end of the FIFO the command reads.
    """

    def __init__(self, printer: JsonPrinter, agent: ChatSorcarAgent, fifo: int) -> None:
        self.printer = printer
        self.agent = agent
        self.fifo = fifo
        self.offered: list[str] = []  # every line written to the FIFO, in order
        self.pending: list[str] = []  # the printer's buffer the Stop landed on
        self.timer: threading.Timer | None = None  # the flush timer of that buffer

    def buffered_at_stop_check(self, frame: FrameType) -> bool:
        """Whether *frame* is the wait's stop check with a line accepted but not flushed.

        A check that finds every offered line flushed offers the next one instead.
        """
        caller = frame.f_back
        if frame.f_code is not _stop_requested.__code__ or caller is None:
            return False
        if caller.f_code is not UsefulTools._consume_stream.__code__:
            return False
        task_id = self.agent.last_task_id
        with self.printer._bash_lock:
            state = self.printer._bash_states.get(task_id)
            if state is not None and state.buffer:
                self.pending, self.timer = list(state.buffer), state.timer
                return True
        if len(self.offered) < _LINES and _persisted_output(task_id) == "".join(self.offered):
            self.offered.append(f"LINE {len(self.offered)}\n")
            os.write(self.fifo, self.offered[-1].encode())
        return False


@posix_only("a FIFO")
def test_stopped_bridge_run_persists_its_buffered_bash_output(tmp_path: Path) -> None:
    """The line accepted right before the Stop lands in the task's transcript.

    The first line the command prints is flushed at once (nothing was
    flushed before it); a later one that reaches the printer within
    100 ms of the last flush is accepted into the buffer, timer pending.
    The wait's next stop check finds it pending and the trace sets the
    run's stop event there; the wait sees the Stop, kills the command
    and drains the pipe (empty: no line was offered after that one),
    and the run unwinds on the Stop's ``KeyboardInterrupt``.  The
    timer's flush is held at its entry meanwhile, so the transcript
    read right after the run tells what the unwinding filed, and the
    released timer then finds nothing left to send.
    """
    fifo_path = tmp_path / "lines"
    os.mkfifo(fifo_path)
    # Both ends in one descriptor: the open does not wait for the command,
    # and the command never reads an end of file (the Stop kills it).
    fifo = os.open(fifo_path, os.O_RDWR)
    # ``exec``: the Stop's group kill lands the instant the line is out,
    # and a child the shell is forking right then can be missed by the
    # kill (and hold the pipe through the drain's 5 s); the exec'd cat
    # is the one process of the group.
    command = f"exec cat {shlex.quote(str(fifo_path))}"
    printer = JsonPrinter()
    stop = threading.Event()
    # The run's thread is bound to its stop event before the agent is
    # built (the agent captures it at construction for its tools), the
    # way the task runner and the task-update thread bind theirs.
    printer._thread_local.stop_event = stop
    try:
        agent = ChatSorcarAgent("bridge-stop-flush")
        lines = _MarkedLines(printer, agent, fifo)
        with (
            serve(_one_bash_call(command), StreamingHandler) as (url, _requests),
            Pause(JsonPrinter.flush_bash_output.__code__, _on_timer) as timer_flush,
        ):
            with (
                AppendWhen(lines.buffered_at_stop_check, stop.set) as pressed,
                pytest.raises(KeyboardInterrupt),
            ):
                agent.run(
                    "stream marked lines, then get stopped",
                    model_name=MODEL,
                    model_config={"base_url": url, "api_key": "local"},
                    printer=printer,
                    work_dir=str(tmp_path),
                    tool_profile="bash",
                    use_memory=False,
                    is_parallel=False,
                    max_budget=1.0,
                )
            assert pressed.made == 1, "the Stop was never pressed"
            task_id = agent.last_task_id
            assert task_id
            # The Stop landed on the one line accepted but not yet flushed...
            assert lines.pending == lines.offered[-1:]
            # ...and the run's unwinding filed it under the task after the
            # lines flushed before it: the timer's flush is still held.
            assert _persisted_output(task_id) == "".join(lines.offered)
    finally:
        printer._thread_local.stop_event = None
        os.close(fifo)
    assert not timer_flush.expired, "the run outlived the hold of the timer's flush"
    assert lines.timer is not None
    lines.timer.join(10)
    assert not lines.timer.is_alive(), "the flush timer did not finish"
    # The released timer sent nothing more...
    assert _persisted_output(task_id) == "".join(lines.offered)
    # ...and the run's per-task state is freed all the same.
    assert agent_state.get(task_id) is None
    assert task_id not in printer._bash_states
    assert task_id not in printer._recordings
