# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The daemon's shared printer locks survive the runner's Stop injection.

The runner's Stop delivers ``KeyboardInterrupt`` to a task thread
with ``PyThreadState_SetAsyncExc``, which CPython raises at the next
check point of the bytecode, including the one right after a
``with lock:``'s ``__enter__`` returned (gh-74174): a plain ``with``
on a task thread leaks the lock, and the daemon has ONE ``WebPrinter``
for every task, so a leaked printer lock wedges printing for the
daemon's life.  Every printer lock a task thread can take therefore
goes through :func:`~kiss.core.locked.locked_call`.

Each test here hammers a real printer path from a worker thread with
hundreds of injections and then asserts that every lock the path takes
is free.  Before the conversion, ``JsonPrinter.tokens_offset``'s
setter leaked ``_lock`` in roughly one of ten injections.

The hammers run in a child process (:func:`run_hammer`): the printer
paths also take the daemon-wide ``agent_state.STATE_LOCK`` (a display
event is filed for persistence through ``agent_state.get``) and
persistence's own lock, and a lock the worker leaked there would wedge
the rest of the pytest session.  ``STATE_LOCK`` is checked by every
hammer; ``test_audit1013_state_lock_injection`` hammers the registry
and the runner's own task-thread sites directly.
"""

from __future__ import annotations

import asyncio
import faulthandler
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future as ConcurrentFuture
from functools import partial
from typing import Any

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve

from kiss.agents.sorcar.persistence import TASK_USAGE_LOCK
from kiss.core.locked import locked_call
from kiss.server.agent_state import AgentState
from kiss.server.json_printer import JsonPrinter
from kiss.server.task_runner import _TaskRunnerMixin
from kiss.server.web_server import WebPrinter
from kiss.tests.lock_injection import (
    INJECTIONS,
    hammer,
    lock_is_free,
    stop_as_it_takes_its_lock,
    stranded_threads,
)
from kiss.tests.server._memory_printer import MemoryPrinter


def _printer_locks(printer: JsonPrinter) -> dict[str, object]:
    return {
        "_lock": printer._lock,
        "_bash_lock": printer._bash_lock,
        "_model_pick_lock": printer._model_pick_lock,
        "delivery_lock": printer.delivery_lock,
    }


class _OffsetWriter:
    """``printer.tokens_offset = n`` on the worker, under its task key."""

    def __init__(self, printer: JsonPrinter) -> None:
        self.printer = printer

    def __call__(self) -> None:
        self.printer._thread_local.task_id = "audit1013-offsets"
        self.printer.tokens_offset = 1


class _Broadcaster:
    """``printer.broadcast`` of a task event on the worker: the delivery path.

    The event is a non-display one (``status``), so the path stays
    within the printer: a display event is also filed for persistence
    through ``agent_state.get``.  A subscribed tab makes the fan-out
    reach the send path (``_ws_lock`` in a ``WebPrinter``).
    """

    def __init__(self, printer: JsonPrinter) -> None:
        self.printer = printer
        printer.subscribe_tab("audit1013-broadcast", "tab-1")

    def __call__(self) -> None:
        self.printer._thread_local.task_id = "audit1013-broadcast"
        self.printer.broadcast({"type": "status", "running": True})


class _DisplayBroadcaster(_Broadcaster):
    """``broadcast`` of a display event: the delivery path plus persistence filing."""

    def __call__(self) -> None:
        self.printer._thread_local.task_id = "audit1013-broadcast"
        self.printer.broadcast({"type": "text_delta", "text": "x"})


class _BashStreamer:
    """``printer.print(type="bash_stream")`` on the worker: the buffering path."""

    def __init__(self, printer: JsonPrinter) -> None:
        self.printer = printer

    def __call__(self) -> None:
        self.printer._thread_local.task_id = "audit1013-bash"
        self.printer.print("line\n", type="bash_stream")
        self.printer.print("ls", type="tool_call", tool_input={})
        self.printer.print("done", type="tool_result", tool_name="Bash", is_error=False)


class _ModelPicker:
    """An agent's ``set_model`` and the end-of-run restore on the worker."""

    def __init__(self, printer: JsonPrinter) -> None:
        self.printer = printer

    def __call__(self) -> None:
        self.printer._thread_local.task_id = "audit1013-pick"
        self.printer.subscribe_tab("audit1013-pick", "tab-1")
        self.printer.broadcast_agent_model_pick("m1", "tab-1")
        self.printer.restore_model_pick("m0", "tab-1")
        self.printer.cleanup_tab("tab-1")


class _Lifecycle:
    """A run's recording lifecycle plus the runner's ``cleanup_task``."""

    def __init__(self, printer: JsonPrinter) -> None:
        self.printer = printer

    def __call__(self) -> None:
        self.printer._thread_local.task_id = "audit1013-life"
        self.printer.start_recording()
        self.printer.ensure_recording_for_task("audit1013-life")
        self.printer.peek_recording_for_task(self.printer.thread_binding())
        self.printer.stop_recording()
        self.printer.cleanup_task("audit1013-life", subscriber_linger_seconds=0)


class _Runner(_TaskRunnerMixin):
    """The runner mixin over a bare ``JsonPrinter``: what ``_persist_subtask_row`` needs."""

    def __init__(self) -> None:
        self.printer = JsonPrinter()


class _SubtaskPersister:
    """``_persist_subtask_row`` on the worker, between two sub-tasks of a run."""

    def __init__(self, runner: _Runner) -> None:
        self.runner = runner
        self.state = AgentState("audit1013-row")

    def __call__(self) -> None:
        self.runner._persist_subtask_row(
            self.state, task_id="audit1013-row", result_summary="r",
            model="m", work_dir="/tmp", sub_start_ms=0, end_event={"type": "task_done"},
        )


_DRIVERS: dict[str, type] = {
    "offset": _OffsetWriter,
    "broadcast": _Broadcaster,
    "broadcast_display": _DisplayBroadcaster,
    "bash_stream": _BashStreamer,
    "model_pick": _ModelPicker,
    "lifecycle": _Lifecycle,
}


def run_hammer(name: str) -> None:
    """Hammer the printer path *name* (``web:<path>`` drives a ``WebPrinter``).

    The child-process body of every printer test: builds the real
    printer and driver, runs :func:`hammer` and checks the per-task
    ``flush_lock``s too.  ``persist`` drives the runner's
    ``_persist_subtask_row`` instead.
    """
    kind, _, path = name.rpartition(":")
    if path == "persist":
        runner = _Runner()
        printer: JsonPrinter = runner.printer
        call: Callable[[], object] = _SubtaskPersister(runner)
    else:
        printer = WebPrinter() if kind == "web" else JsonPrinter()
        call = _DRIVERS[path](printer)
    locks = _printer_locks(printer)
    if isinstance(printer, WebPrinter):
        locks["_ws_lock"] = printer._ws_lock
    if path == "persist":
        locks["TASK_USAGE_LOCK"] = TASK_USAGE_LOCK
    hammer(call, locks)
    for state in list(printer._bash_states.values()):
        assert lock_is_free(state.flush_lock), "an interrupt leaked flush_lock"


def _hammer_isolated(name: str) -> None:
    """Run :func:`run_hammer` for *name* in a child process and relay its verdict."""
    _run_isolated(f"run_hammer({name!r})")


def _run_isolated(call: str) -> None:
    """Run *call*, a call of a function of this module, in a child process and relay its verdict."""
    proc = subprocess.run(
        [sys.executable, "-c", f"import {__name__} as m; m.{call}"],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]


class TestJsonPrinterLocks:
    """No ``JsonPrinter`` path a task thread runs can leak a printer lock."""

    @pytest.mark.parametrize("path", sorted(_DRIVERS))
    def test_path(self, path: str) -> None:
        _hammer_isolated(path)


class TestWebPrinterLocks:
    """The daemon's one ``WebPrinter``: delivery, worktree tracking and send paths."""

    @pytest.mark.parametrize("path", ["broadcast", "broadcast_display", "bash_stream"])
    def test_path(self, path: str) -> None:
        _hammer_isolated("web:" + path)


class TestTaskRunnerLocks:
    def test_persist_subtask_row(self) -> None:
        _hammer_isolated("persist")


class _ReentrantSection:
    """An outer ``locked_call`` whose body loops inner ``locked_call``s on the same lock.

    The shape of the runner's setup-failure path, which holds
    ``delivery_lock`` while ``broadcast`` takes it again.  After every
    inner call, interrupted or not, the outer hold must still be the
    thread's: an inner release may only undo the inner acquisition.
    """

    def __init__(self, lock: threading.RLock) -> None:
        self.lock = lock
        self.inner_calls = 0
        self.outer_lost = 0

    def __call__(self) -> None:
        locked_call(self.lock, self._inner_loop)

    def _inner_loop(self) -> None:
        for _ in range(1000):
            try:
                locked_call(self.lock, _noop)
            except KeyboardInterrupt:
                pass
            self.inner_calls += 1
            if not self.lock._is_owned():  # type: ignore[attr-defined]
                self.outer_lost += 1


def _noop() -> None:
    pass


class TestReentrantHold:
    """``delivery_lock`` is held re-entrantly by the runner's setup-failure
    broadcast: an interrupt inside the inner ``locked_call`` never
    releases the outer hold."""

    def test_inner_interrupts_keep_outer_hold(self) -> None:
        lock = threading.RLock()
        section = _ReentrantSection(lock)
        hammer(section, {"lock": lock})
        assert section.inner_calls > INJECTIONS
        assert section.outer_lost == 0


def _stream_under_profile(
    printer: JsonPrinter, profile: Any, raised: list[tuple[str, BaseException]],
) -> None:
    """Thread body: print bash fragments under the profile hook until one starts the timer.

    A fragment is buffered (and the flush timer started) only when it
    comes less than 0.1 s after the previous send; one delayed past
    that is sent at once and sets the clock for the next.  Each attempt
    has its own text, so the one the Stop interrupted is known.
    """
    printer._thread_local.task_id = "fx44b-flush-timer"
    printer.print("first\n", type="bash_stream")  # sent at once
    sys.setprofile(profile)
    try:
        for attempt in range(50):
            text = f"burst-{attempt}\n"
            try:
                printer.print(text, type="bash_stream")
            except BaseException as exc:  # noqa: BLE001 — the injected Stop is expected
                raised.append((text, exc))
                return
    finally:
        sys.setprofile(None)


def test_a_stop_as_the_bash_flush_timer_starts_still_sends_the_output() -> None:
    """The forced Stop landing where the flush timer's start has taken its lock strands no timer.

    A burst of a command's output is buffered on the task's thread and
    a 0.1 s timer started to send it.  ``Thread.start()`` ends in a wait
    for the thread to come up, which enters a ``threading.Condition``:
    the Stop raised as its ``__enter__`` returns left the lock held
    (gh-74174), so the timer's thread never ran and stayed for good, and
    the buffered output waited for the command's end, no other timer
    being started while one is set.
    """
    printer = MemoryPrinter()
    printer.subscribe_tab("fx44b-flush-timer", "tab-fx44b")
    raised: list[tuple[str, BaseException]] = []
    before = threading.enumerate()
    profile = stop_as_it_takes_its_lock(
        threading.Event.wait, threading.Thread.start, JsonPrinter._append_bash_fragment,
    )
    worker = threading.Thread(
        target=_stream_under_profile, args=(printer, profile, raised), daemon=True,
    )
    worker.start()
    worker.join(20)
    assert not worker.is_alive()
    assert [type(exc) for _text, exc in raised] == [KeyboardInterrupt]
    assert stranded_threads(before) == []
    sent = "".join(
        event.get("text", "") for event in printer.emitted if event.get("type") == "system_output"
    )
    assert raised[0][0] in sent


async def _serve_page(
    printer: WebPrinter, endpoints: asyncio.Queue[ServerConnection], endpoint: ServerConnection,
) -> None:
    """Connection handler: *endpoint* is a local page of *printer* until it closes."""
    printer.add_client(endpoint, local=True)
    await endpoints.put(endpoint)
    await endpoint.wait_closed()
    printer.remove_client(endpoint)


def _send_under_profile(
    send: Callable[[], None], profile: Any, raised: list[BaseException],
) -> None:
    """Thread body: make *send*, a hand-over to the loop, under the profile hook; note its raise."""
    sys.setprofile(profile)
    try:
        send()
    except BaseException as exc:  # noqa: BLE001 — the injected Stop is expected
        raised.append(exc)
    finally:
        sys.setprofile(None)


async def _stop_in_send_hand_off(left: bool) -> None:
    """Stop a sender where it has taken the lock of its send's future (*left*: to cancel it)."""
    printer = WebPrinter()
    printer._loop = asyncio.get_running_loop()
    endpoints: asyncio.Queue[ServerConnection] = asyncio.Queue()
    async with serve(partial(_serve_page, printer, endpoints), "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        async with connect(f"ws://127.0.0.1:{port}") as client:
            endpoint = await endpoints.get()
            if left:  # as when the page's handler ended under a fan-out that had picked it
                printer.remove_client(endpoint)
            taker = ConcurrentFuture.cancel if left else ConcurrentFuture.add_done_callback
            profile = stop_as_it_takes_its_lock(taker, WebPrinter._schedule_send)
            raised: list[BaseException] = []
            send = partial(printer._schedule_send, endpoint, "one")
            sender = threading.Thread(
                target=_send_under_profile, args=(send, profile, raised), daemon=True,
            )
            sender.start()
            await asyncio.to_thread(sender.join)
            assert [type(exc) for exc in raised] == [KeyboardInterrupt]
            if left:
                return
            assert await client.recv() == "one"
            while printer._pending_sends[endpoint]:
                await asyncio.sleep(0.01)
            assert printer._send_backlog[endpoint] == 0


def run_stopped_send(left: bool) -> None:
    """Child-process body of the test below; a loop that is blocked ends it with the stacks."""
    faulthandler.dump_traceback_later(60, exit=True)
    asyncio.run(_stop_in_send_hand_off(left))


@pytest.mark.parametrize("left", [False, True])
def test_a_stop_as_a_send_is_handed_over_leaves_the_event_loop_running(left: bool) -> None:
    """The forced Stop landing where a sender took the lock of its send's future blocks no loop.

    A task thread hands each send to the daemon's event loop and then
    takes the lock of the send's ``concurrent.futures.Future`` itself:
    to register the callback that takes the send off the page's
    backlog, or (*left*) to cancel the send of a page that unregistered
    meanwhile.  The Stop raised as that ``Condition.__enter__`` returned
    left the lock held (gh-74174), and the loop, which takes it to chain
    the send and to complete it, waited for it for good: no page of the
    daemon was served again.  The send was never taken off the backlog
    either.  In a child process: a blocked loop cannot be unblocked.
    """
    _run_isolated(f"run_stopped_send({left!r})")


async def _stop_in_fan_out() -> None:
    """Stop a sender where it has taken the lock of the first send of a frame for two pages."""
    printer = WebPrinter()
    printer._loop = asyncio.get_running_loop()
    endpoints: asyncio.Queue[ServerConnection] = asyncio.Queue()
    async with serve(partial(_serve_page, printer, endpoints), "127.0.0.1", 0) as server:
        url = f"ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}"
        async with connect(url) as first, connect(url) as second:
            pages = [await endpoints.get(), await endpoints.get()]
            profile = stop_as_it_takes_its_lock(
                ConcurrentFuture.add_done_callback, WebPrinter._send_to_ws_clients,
            )
            raised: list[BaseException] = []
            send = partial(printer._send_to_ws_clients, "one")
            sender = threading.Thread(
                target=_send_under_profile, args=(send, profile, raised), daemon=True,
            )
            sender.start()
            await asyncio.to_thread(sender.join)
            assert [type(exc) for exc in raised] == [KeyboardInterrupt]
            assert [await first.recv(), await second.recv()] == ["one", "one"]
            for page in pages:
                while printer._pending_sends[page]:
                    await asyncio.sleep(0.01)
                assert printer._send_backlog[page] == 0


def run_stopped_fan_out() -> None:
    """Child-process body of the test below; a loop that is blocked ends it with the stacks."""
    faulthandler.dump_traceback_later(60, exit=True)
    asyncio.run(_stop_in_fan_out())


def test_a_stop_as_a_frame_is_fanned_out_is_raised_once_every_page_is_sent_it() -> None:
    """The forced Stop landing in the fan-out of a frame is raised after the send to its last page.

    A frame for the clients of a tab is queued for all of them in one
    step, under one mark against an injected Stop
    (``WebPrinter._send_to_ws_clients``).  The Stop lands where the
    sender has taken the lock of the first page's send, as above: it
    is raised in the sender, both pages are sent the frame (marked one
    send at a time, the second page was sent nothing of an event the
    first one had), and both sends are taken off their backlog.
    """
    _run_isolated("run_stopped_fan_out()")
