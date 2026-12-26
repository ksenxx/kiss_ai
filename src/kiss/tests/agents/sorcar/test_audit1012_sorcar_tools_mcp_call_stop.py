# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop must end an MCP tool call (or connect) promptly.

Audit 2026-10-12 (sorcar-tools).  ``MCPManager.call_tool`` waited for the
result with one ``future.result(timeout=CALL_TIMEOUT + 5)``: a single
blocking C call of up to 305 s.  A tool-panel Stop is delivered to the
tool thread as an injected ``ToolCallInterrupted`` (a task Stop as an
injected ``KeyboardInterrupt``), which only lands at a bytecode boundary,
so the Stop was ignored until the MCP tool returned on its own or the
timeout expired.  ``connect()``'s ``ready.wait(CONNECT_TIMEOUT)`` had the
same shape (60 s against a server that is slow to start).

The tests spawn a REAL stdio server (FastMCP, or a child that never
speaks MCP) and deliver the Stop through the real
:mod:`kiss.core.tool_interrupt` machinery; no mocks.  No test relies on
a tool's duration: the server's tool runs until the test opens its
gate (a file), and the Stop is delivered once the calling thread is
seen in the wait it must cut short.
"""

from __future__ import annotations

import concurrent.futures
import functools
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar.mcp_servers import MCPManager, MCPServerConfig, _connection_key
from kiss.core.tool_interrupt import (
    ToolCallInterrupted,
    end_tool_call,
    inject_async_exception,
    interrupt_tool_call,
    new_tool_call,
    register_tool_call,
    result_interruptible,
    unregister_tool_call,
    wait_interruptible,
)
from kiss.tests.agents.sorcar.test_audit1016_sorcar_tools_mcp_parallel_connect import (
    silent_config,
)

_SERVER_SCRIPT = """
import os
import time
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("stopsrv")


@mcp.tool()
def hold(gate: str) -> str:
    \"\"\"Return "done" once the file *gate* exists, "closed" when it does not within 60 s.\"\"\"
    deadline = time.monotonic() + 60
    while not os.path.exists(gate):
        if time.monotonic() >= deadline:
            return "closed"
        time.sleep(0.01)
    return "done"


if __name__ == "__main__":
    mcp.run()
"""


def _config(tmp_path: Path) -> MCPServerConfig:
    script = tmp_path / "stopsrv.py"
    script.write_text(_SERVER_SCRIPT, encoding="utf-8")
    return MCPServerConfig(
        name="stopsrv", transport="stdio", command=sys.executable, args=(str(script),),
    )


def waits_in(code: Any, thread: threading.Thread) -> bool:
    """Whether a frame running *code* is on *thread*'s stack.

    The ``ready`` of :func:`run_interrupted`, with *code* bound to the
    code object of the wait the Stop must cut short.

    Args:
        code: A function's ``__code__``.
        thread: A started thread.

    Returns:
        ``True`` when one of the thread's frames runs *code*.
    """
    assert thread.ident is not None
    frame = sys._current_frames().get(thread.ident)
    while frame is not None and frame.f_code is not code:
        frame = frame.f_back
    return frame is not None


def _connecting(started: Path, thread: threading.Thread) -> bool:
    """Whether the server's child runs (it made *started*) and *thread* waits for its handshake."""
    return started.exists() and waits_in(wait_interruptible.__code__, thread)


def _run_registered(name: str, work: Callable[[], object], outcome: dict[str, object]) -> None:
    """Thread body: run *work* as the registered tool call *name*, its end in *outcome*.

    ``result`` is what *work* returned, ``interrupted`` is set when the
    Stop surfaced as ``ToolCallInterrupted`` and ``error`` is any other
    exception.  ``injected`` is set when the watchdog's forced
    injection, armed a grace period after the Stop, fired for the call:
    the wait did not end through its cooperative check.
    """
    token = new_tool_call(name)
    register_tool_call(token)
    try:
        try:
            outcome["result"] = work()
            end_tool_call(token)
        except ToolCallInterrupted:
            outcome["interrupted"] = True
        except BaseException as exc:  # noqa: BLE001 — the thread records any outcome
            outcome["error"] = exc
    finally:
        unregister_tool_call(token)
        if token.injected:
            outcome["injected"] = True


def _stop_once_ready(
    thread: threading.Thread, name: str, ready: Callable[[threading.Thread], bool],
) -> float:
    """Deliver the Stop of tool call *name* to *thread* once ``ready(thread)``; return its time.

    Bounded: it fails when the thread ends first, or is not ready within 30 s.
    """
    deadline = time.monotonic() + 30
    while not ready(thread):
        assert thread.is_alive(), f"{name} ended before its Stop"
        assert time.monotonic() < deadline, f"{name} was not ready for its Stop within 30 s"
        time.sleep(0.01)
    assert thread.ident is not None
    stopped = time.monotonic()
    assert interrupt_tool_call(thread.ident, name), f"{name} is not the thread's running call"
    return stopped


def run_interrupted(
    name: str,
    work: Callable[[], object],
    ready: Callable[[threading.Thread], bool],
    release: Callable[[], object],
) -> tuple[dict[str, object], float]:
    """Run *work* as tool call *name* on a thread and Stop it once ``ready(thread)``.

    The registered-tool runner of the Stop tests: nothing is slept
    through, and the thread is joined whether the Stop was honoured,
    ignored or never delivered.

    Args:
        name: The tool call's name.
        work: The call.  It must wait until it is stopped or *release* is called.
        ready: Whether the thread it is given is in the wait the Stop must
            cut short (:func:`waits_in` with ``result_interruptible`` or
            ``wait_interruptible``, :func:`_connecting`).
        release: Ends what *work* waits for.  Called once the Stop was
            delivered and the thread waited for, or the Stop missed.

    Returns:
        The outcome :func:`_run_registered` recorded (``{"interrupted":
        True}`` when the Stop surfaced as ``ToolCallInterrupted`` through
        the wait's cooperative check) and the seconds between the Stop
        and the call's return.
    """
    outcome: dict[str, object] = {}
    thread = threading.Thread(target=_run_registered, args=(name, work, outcome), daemon=True)
    thread.start()
    try:
        stopped = _stop_once_ready(thread, name, ready)
        thread.join(30)
        elapsed = time.monotonic() - stopped
    finally:
        release()
        thread.join(30)
    assert not thread.is_alive(), f"{name} outlived its Stop and its release"
    return outcome, elapsed


@pytest.mark.usefixtures("real_stdin")
def test_call_tool_stops_promptly(tmp_path: Path) -> None:
    manager = MCPManager()
    config = _config(tmp_path)
    gate = tmp_path / "gate"
    try:
        conn = manager.connect(config)
        assert conn.error == "", conn.error
        key = _connection_key(config)
        # The Stop must end the call while the closed gate keeps its tool
        # running on the server.
        outcome, elapsed = run_interrupted(
            "hold",
            functools.partial(manager.call_tool, key, "hold", {"gate": str(gate)}),
            functools.partial(waits_in, result_interruptible.__code__),
            gate.touch,
        )
        assert outcome == {"interrupted": True}
        assert elapsed < 10, elapsed
        # The lease was released: the connection is evictable again and
        # a later call on it still works.
        assert conn.in_flight == 0
        assert manager.call_tool(key, "hold", {"gate": str(gate)}) == "done"
    finally:
        manager.shutdown()


class _PauseInFutureCancel:
    """Profile hook parking the thread as it enters ``Future.cancel``, until resumed."""

    def __init__(self) -> None:
        self.future: concurrent.futures.Future[Any] | None = None
        self.reached = threading.Event()
        self.resume = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event == "call" and frame.f_code is concurrent.futures.Future.cancel.__code__:
            sys.setprofile(None)
            self.future = frame.f_locals["self"]
            self.reached.set()
            self.resume.wait(60)


def _call_under_hook(hook: Any, manager: MCPManager, key: str, gate: Path) -> str:
    """Call the ``hold`` tool, which runs until *gate* exists, under the profile *hook*."""
    sys.setprofile(hook)
    try:
        return manager.call_tool(key, "hold", {"gate": str(gate)})
    finally:
        sys.setprofile(None)


def _blocked_in(thread: threading.Thread, code: Any, timeout: float) -> bool:
    """Whether *thread* reaches (and stays in) a frame running *code* within *timeout*."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert thread.ident is not None
        frame = sys._current_frames().get(thread.ident)
        if frame is not None and frame.f_code is code:
            return True
        time.sleep(0.01)
    return False


def _waits_with_one_lease(conn: Any, thread: threading.Thread) -> bool:
    """Whether *thread* waits for its call's answer, the call's lease the only one of *conn*.

    A wait seen with no lease counted, or with more than one, fails here:
    the zero the test finds after the Stop would say nothing of a lease
    that was never taken.
    """
    if not waits_in(result_interruptible.__code__, thread):
        return False
    assert conn.in_flight == 1, f"{conn.in_flight} leases while the call waits for its answer"
    return True


@pytest.mark.usefixtures("real_stdin")
def test_stop_inside_the_calls_cancel_does_not_wedge_the_manager_loop(tmp_path: Path) -> None:
    """A Stop landing in ``call_tool``'s cancellation must not leave the loop blocked for good.

    The cleanup cancelled the call's future on the task thread.
    ``Future.cancel`` takes the future's condition with a plain
    ``with``, and a Stop delivered right after its ``__enter__``
    (CPython gh-74174, here made certain by a contended acquisition)
    leaves that condition held by a thread that then dies.  When the
    call later completed, the loop's ``_settle`` blocked on it for
    ever: every MCP connection of the daemon shares that loop.  The
    cancellation now runs on the loop thread, which receives no
    injections.
    """
    manager = MCPManager()
    config = _config(tmp_path)
    gate = tmp_path / "gate"
    pause = _PauseInFutureCancel()
    outcome: dict[str, object] = {}
    caller: threading.Thread | None = None
    try:
        conn = manager.connect(config)
        assert conn.error == "", conn.error
        key = _connection_key(config)
        work = functools.partial(_call_under_hook, pause, manager, key, gate)
        caller = threading.Thread(
            target=_run_registered, args=("hold", work, outcome), daemon=True
        )
        caller.start()
        # The panel Stop, once the call waits for its answer: the wait
        # raises and the cleanup runs while the closed gate keeps the tool
        # executing on the server.
        _stop_once_ready(caller, "hold", functools.partial(_waits_with_one_lease, conn))
        assert caller.ident is not None
        deadline = time.monotonic() + 30
        while not pause.reached.is_set() and caller.is_alive():
            assert time.monotonic() < deadline, "the Stop neither cancelled nor ended the call"
            pause.reached.wait(0.05)
        if pause.reached.is_set():
            # The cleanup cancels on the task thread: hold the future's
            # condition so that thread blocks in ``__enter__``, deliver
            # the Stop there, then let it acquire.
            future = pause.future
            assert future is not None
            with future._condition:  # type: ignore[attr-defined]
                pause.resume.set()
                assert _blocked_in(caller, threading.Condition.__enter__.__code__, 10)
                inject_async_exception(caller.ident, KeyboardInterrupt)
        caller.join(30)
        assert not caller.is_alive(), "call_tool() did not return"
        assert outcome and "result" not in outcome, outcome
        # The gate opens and the server finishes the tool: the loop settles
        # the call, taking it out of ``conn.calls`` in the callback that hands
        # its outcome over, so a heartbeat queued after that runs only once
        # the hand-over is done.
        gate.touch()
        deadline = time.monotonic() + 30
        while conn.calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not conn.calls, "the loop never settled the call"
        heartbeat = threading.Event()
        manager._loop.call_soon_threadsafe(heartbeat.set)
        assert heartbeat.wait(30), "the manager loop is wedged on the call's future"
        assert conn.in_flight == 0, "the Stop left the call's lease on the connection"
        assert manager.call_tool(key, "hold", {"gate": str(gate)}) == "done"
    finally:
        pause.resume.set()
        gate.touch()
        if caller is not None and caller.ident is not None:
            caller.join(30)
        manager.shutdown()


@pytest.mark.usefixtures("real_stdin")
def test_connect_stops_promptly(tmp_path: Path) -> None:
    """A Stop ends the wait for the handshake of a server that runs and does not answer."""
    manager = MCPManager()
    started = tmp_path / "started"
    config = silent_config("stopsrv", lifetime=60.0, started=started)
    try:
        outcome, elapsed = run_interrupted(
            "connect_mcp_server",
            functools.partial(manager.connect, config),
            functools.partial(_connecting, started),
            manager.shutdown,
        )
        assert outcome == {"interrupted": True}
        assert elapsed < 10, elapsed
    finally:
        manager.shutdown()
