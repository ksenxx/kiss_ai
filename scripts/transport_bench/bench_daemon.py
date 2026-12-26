# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A real ``kiss-web`` daemon under benchmark control.

Starts a :class:`kiss.server.web_server.RemoteAccessServer` inside the
isolated ``KISS_HOME`` of its environment (so the developer's ``~/.kiss``
is never touched), serving loopback pages, TLS peers, local clients and
machine links exactly as production does, then obeys one-line commands
on stdin:

``cpu``
    Answer ``CPU <process_time_ns>``: the daemon's CPU time over all
    threads at nanosecond resolution (``/proc/<pid>/stat`` only has
    10 ms ticks).
``link <machine> <count>``
    Open *count* fresh links to the registered *machine*, one after the
    other, and time each from the dial to its first reply (handshake,
    login and one ``getMachineLoad``).  Answers ``LINK <json list of ns>``.
``loop``
    Answer ``LOOP <thread_time_ns>``: the CPU time of the thread that
    runs the event loop, which is the time the loop spent working.
``stops``
    Answer ``STOPS <json>``: what the stop probe (:class:`StopProbe`)
    noted since the last ``stops``, and the collector's state.
``heap``
    Answer ``HEAP <json>``: the containers the collector tracks, by
    type, and how long a full collection takes now (:func:`heap_census`).
    It stops the daemon for that long: for probes, not for measured runs.
``quit``
    Stop the daemon.

Before it serves, every ``--seed-chat <events>:<bytes>`` stores one
finished chat whose replayed transcript has that many events and bytes
(runs of streamed text, tool calls and their results) for the replay
workloads.

Prints ``READY <json>`` on stdout once the listener is up: ``pid``,
``port``, ``endpoint`` (the local endpoint file) and ``chats`` (the
``chat`` and ``task`` ids of each seeded chat, in order).  The events of a workload are
streamed by a task this daemon runs (:mod:`bench_sea`), which finds the
server as :data:`SERVER`.

Two switches of the environment serve probes of the garbage collector's
pauses.  ``BENCH_GC_LOG=1`` writes one line to stderr (the daemon's log)
for each full collection and for each younger one of 3 ms or more:
``GC gen<n> <ms> ms collected=<objects> wall=<epoch> count=<counts>
frozen=<objects>``.  ``BENCH_NO_FREEZE=1`` leaves out the freeze of the
start-up heap (``web_server.settle_heap``), ``BENCH_NO_WARM=1`` the
compression of the page's files at the start (``web_server.warm_page``).
``BENCH_NO_PROBE=1`` runs
the daemon without the stop probe (``stops`` then answers with nothing
noted), which is how the probe's own cost is measured.
``BENCH_STALL_TRACE=<ms>`` starts a thread that writes the stacks of the
loop's thread and of every thread that is not waiting to stderr, one
``STALL <json>`` line, whenever the probe's timer is that late
(:func:`watch_stalls`): what the loop was doing, or what kept it from
running.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import runpy
import sys
import threading
import time
import traceback
from pathlib import Path
from types import FrameType
from typing import Any

from bench_sea import filler

SERVER: Any = None
"""The running server; the benchmark SEA streams through its printer."""

_collection_began = 0.0
"""When the collection that is running began (``time.perf_counter``)."""


def _note_collection(phase: str, info: dict[str, int]) -> None:
    """Log a full collection, or a younger one of 3 ms or more, once it ends (``gc.callbacks``)."""
    global _collection_began
    if phase == "start":
        _collection_began = time.perf_counter()
        return
    ms = (time.perf_counter() - _collection_began) * 1e3
    if info["generation"] == 2 or ms >= 3:
        print(f"GC gen{info['generation']} {ms:.1f} ms collected={info['collected']} "
              f"wall={time.time():.4f} count={gc.get_count()} walked={info.get('candidates')} "
              f"thread={threading.current_thread().name}",
              file=sys.stderr, flush=True)
        if ms >= 12 and os.environ.get("BENCH_GC_LOG") == "stack":  # exploration: who allocates
            frames = traceback.extract_stack(limit=14)[:-1]
            print("GC-STACK " + " < ".join(
                f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}" for f in reversed(frames)
            ), file=sys.stderr, flush=True)


if os.environ.get("BENCH_GC_LOG"):
    gc.callbacks.append(_note_collection)

def trace_commands(path: str) -> None:
    """Append one line per backend command to *path*: type, start, wall and CPU milliseconds.

    An exploration aid (``BENCH_CMD_TRACE``): a command whose wall time
    is far above its CPU time waited (for a lock, the interpreter, the
    disk).
    """
    from kiss.server.server import AgentServer

    inner = AgentServer._handle_command
    out = open(path, "a", buffering=1)  # noqa: SIM115 - lives as long as the daemon

    def traced(self: AgentServer, cmd: dict) -> None:
        wall, cpu = time.time(), time.thread_time()
        try:
            inner(self, cmd)
        finally:
            out.write(
                f"{wall:.4f} {cmd.get('type')} wall_ms={(time.time() - wall) * 1e3:.1f} "
                f"cpu_ms={(time.thread_time() - cpu) * 1e3:.1f} "
                f"thread={threading.current_thread().name}\n"
            )

    AgentServer._handle_command = traced  # type: ignore[method-assign]


PROBE_PERIOD = 0.002
"""Seconds from one tick of the stop probe to the time the next one is due."""

STOP_FLOOR = 0.010
"""A tick that runs this many seconds late, or later, is noted as a stop."""


class StopProbe:
    """Notes when the event loop did not run: a timer of the loop that knows when it was due.

    A tick is due :data:`PROBE_PERIOD` after the one before it.  The
    loop gets to a tick late when it was kept from running its timers:
    by a collection of the garbage collector (which stops every
    thread), by a handler that ran long, by a call that blocked the
    loop's thread, or by another thread that held the interpreter
    lock.  A stop that lasted ``D`` is seen as a tick ``D -
    PROBE_PERIOD`` to ``D`` late; it is noted with the wall time it
    ended at once it is :data:`STOP_FLOOR` late.  The collector's own
    callbacks give the exact length of every collection of a
    millisecond or more, and of every full one.

    The probe costs the loop one timer every 2 ms: 17 to 25
    microseconds of the loop's thread per tick, 8 to 9 ms of CPU per
    second of the daemon's life (0.85% of one core; an idle loop wakes
    500 times a second for it).  *ticking* false leaves the timer out
    and keeps the collector's callbacks.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, ticking: bool = True) -> None:
        self.loop = loop
        self.stops: list[list[float]] = []
        self.collections: list[list[float]] = []
        self.ticks = 0
        self.beat = time.monotonic()
        self._began = 0.0
        self._due = loop.time() + PROBE_PERIOD
        if ticking:
            loop.call_at(self._due, self._tick)
        gc.callbacks.append(self._collected)

    def _tick(self) -> None:
        """Note how late this tick is and set the next one."""
        now = self.loop.time()
        late = now - self._due
        if late >= STOP_FLOOR:
            self.stops.append([time.time(), late])
        self.ticks += 1
        self.beat = now
        self._due = now + PROBE_PERIOD
        self.loop.call_at(self._due, self._tick)

    def _collected(self, phase: str, info: dict[str, int]) -> None:
        """Note a collection of a millisecond or more, and every full one (``gc.callbacks``)."""
        if phase == "start":
            self._began = time.perf_counter()
            return
        seconds = time.perf_counter() - self._began
        if seconds >= 0.001 or info["generation"] == 2:
            self.collections.append(
                [time.time(), seconds, info["generation"], info["collected"]])

    def take(self) -> dict[str, Any]:
        """Return what was noted since the last call, with the collector's state, and forget it.

        ``stops`` are ``[wall time of the end, seconds late]``,
        ``collections`` are ``[wall time of the end, seconds,
        generation, objects collected]``.
        """
        taken = {
            "stops": self.stops, "collections": self.collections, "ticks": self.ticks,
            "wall": time.time(), "gc_enabled": gc.isenabled(), "gc_count": gc.get_count(),
            # Not ``gc.get_freeze_count()``: it walks the frozen list, 43 ns
            # an object, on this loop (20 to 30 ms for 500,000: a stop of
            # the probe's own making at every workload's end).
            "gc_threshold": gc.get_threshold(),
            "gc_stats": gc.get_stats(),
        }
        self.stops = []
        self.collections = []
        self.ticks = 0
        return taken


_WAITING = ("threading.py", "queue.py", "selectors.py", "socket.py", "ssl.py", "subprocess.py")
"""Files whose functions wait: a thread whose innermost frame is in one of them is not shown."""


def frames_of(frame: FrameType, depth: int = 14) -> list[str]:
    """Return the innermost *depth* frames of *frame* as ``file:line function``, innermost last."""
    found = [
        f"{Path(one.filename).name}:{one.lineno} {one.name}"
        for one in traceback.extract_stack(frame)
    ]
    return found[-depth:]


def watch_stalls(probe: StopProbe, loop_thread: int, floor: float) -> None:
    """Write the threads' stacks to stderr whenever the probe's timer is *floor* seconds late.

    Runs in a thread of its own, which needs the interpreter lock as
    the loop does: while a handler of the loop runs long it sees the
    loop's stack in the middle of it; while a collection or another
    thread's call holds the lock it runs right after, and sees where
    each thread stands then.  One line per stall, at its first sight.
    """
    seen = 0.0
    while True:
        time.sleep(0.004)
        beat = probe.beat
        late = time.monotonic() - beat - PROBE_PERIOD
        if late < floor or beat == seen:
            continue
        seen = beat
        frames = sys._current_frames()
        others = {}
        for ident, frame in frames.items():
            stack = frames_of(frame)
            if ident not in (loop_thread, threading.get_ident()) and not stack[-1].startswith(
                _WAITING,
            ):
                others[str(ident)] = stack
        noted = {"late_ms": late * 1e3, "wall": time.time(),
                 "loop": frames_of(frames[loop_thread]), "others": others}
        print(f"STALL {json.dumps(noted)}", file=sys.stderr, flush=True)


def heap_census() -> dict[str, Any]:
    """Count the containers the collector tracks, by type, and time a full collection.

    ``tracked`` are the containers a full collection walks (the frozen
    ones, ``frozen``, are not among them), ``types`` the forty most
    numerous types among them with their counts, ``collect_ms`` the
    time of a full collection made right after the count and
    ``collected`` what it freed.
    """
    counts: dict[str, int] = {}
    tracked = 0
    for obj in gc.get_objects():
        tracked += 1
        kind = type(obj)
        name = f"{kind.__module__}.{kind.__qualname__}"
        counts[name] = counts.get(name, 0) + 1
    top = sorted(counts.items(), key=lambda item: -item[1])[:40]
    began = time.perf_counter()
    collected = gc.collect()
    return {
        "tracked": tracked, "frozen": gc.get_freeze_count(), "types": top,
        "collect_ms": (time.perf_counter() - began) * 1e3, "collected": collected,
    }


_STEP_EVENTS = 4
"""Events of one replayed step: its text, the text's end, a tool call and its result."""


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--password", default="")
    ap.add_argument("--config", default="{}")
    ap.add_argument("--seed-chat", action="append", default=[])
    return ap.parse_args()


def seed_events(events: int, total_bytes: int) -> list[dict[str, Any]]:
    """Return the stored events of a finished task that replays as *events* events.

    A step is five streamed text deltas (a replay joins them into one
    event), their ``text_end``, a ``Bash`` tool call and its result,
    which carries what is left of the step's share of *total_bytes*,
    the size of the replayed transcript's JSON.
    """
    text = filler(1 << 18, seed=11)
    span = len(text) - 65536
    out: list[dict[str, Any]] = []
    result_chars = max(64, total_bytes * _STEP_EVENTS // events - 1000)
    for step in range(events // _STEP_EVENTS):
        at = (step * 7919) % span
        out += [{"type": "text_delta", "text": text[at + i * 97: at + i * 97 + 96]}
                for i in range(5)]
        out.append({"type": "text_end"})
        out.append({
            "type": "tool_call", "name": "Bash", "callId": step,
            "description": text[at: at + 60], "command": text[at + 200: at + 400],
        })
        out.append({
            "type": "tool_result", "content": text[at + 500: at + 500 + result_chars],
            "is_error": False, "tool_name": "Bash",
        })
    return out


def _seed_chat(spec: str) -> dict[str, str]:
    """Store the chat a ``--seed-chat`` asks for; return its ``chat`` and ``task`` ids."""
    from kiss.agents.sorcar import persistence as th

    events, total_bytes = (int(part) for part in spec.split(":"))
    task_id, chat_id = th._add_task("replay benchmark: a long finished chat")
    for event in seed_events(events, total_bytes):
        th._queue_chat_event(event, task_id)
    th._flush_chat_events(task_id)
    th._save_task_result("<p>done</p>", task_id=task_id, success=True)
    return {"chat": chat_id, "task": task_id}


def _time_links(name: str, count: int) -> list[int]:
    """Time *count* fresh links to machine *name*, dial to first reply, in nanoseconds.

    The request is the owner's, as a daemon stamps what it forwards
    for its owner: a machine answers a link nothing but that
    daemon's own business when a command names no user.
    """
    from kiss.agents.sorcar import machines

    machine = machines.find_machine(name)
    if machine is None:
        raise RuntimeError(f"no machine named {name!r}")
    spans: list[int] = []
    for _ in range(count):
        link = machines.MachineLink(machine)
        started = time.monotonic_ns()
        link.request({"type": "getMachineLoad", "user": "", "isOwner": True}, "machineLoad")
        spans.append(time.monotonic_ns() - started)
        link.close()
    return spans


async def _serve(ns: argparse.Namespace) -> None:
    global SERVER
    from kiss.core.config import kiss_home
    from kiss.core.user_config import save_config
    from kiss.server.web_server import RemoteAccessServer, settle_heap, warm_page_soon

    home = Path(kiss_home())
    save_config({"remote_password": ns.password, **json.loads(ns.config)})
    chats = [_seed_chat(spec) for spec in ns.seed_chat]
    if chats:
        from kiss.agents.sorcar import persistence

        persistence._close_thread_db()
    endpoint_file = home / "sorcar-local.json"
    SERVER = RemoteAccessServer(
        host="0.0.0.0", port=ns.port, work_dir=ns.work_dir,
        url_file=home / "remote-url.json", local_endpoint_file=endpoint_file,
        scheduler=False,
    )
    if not os.environ.get("BENCH_NO_FREEZE"):
        settle_heap()  # as the daemon's own entry point does (``web_server.main``)
    if not os.environ.get("BENCH_NO_WARM"):  # as it does too
        warm_page_soon()
    if os.environ.get("BENCH_SWITCH_INTERVAL"):  # an exploration knob, never set in a measured run
        sys.setswitchinterval(float(os.environ["BENCH_SWITCH_INTERVAL"]))
    if os.environ.get("BENCH_CMD_TRACE"):  # exploration: wall and CPU time of every command
        trace_commands(os.environ["BENCH_CMD_TRACE"] + f".{ns.port}")
    if os.environ.get("BENCH_PLUGIN"):  # exploration: a script run in the daemon before it starts
        runpy.run_path(os.environ["BENCH_PLUGIN"], {"PORT": ns.port})
    await SERVER.start_async()
    ready = {"pid": os.getpid(), "port": ns.port, "endpoint": str(endpoint_file), "chats": chats}
    print(f"READY {json.dumps(ready)}", flush=True)

    loop = asyncio.get_running_loop()
    probe = StopProbe(loop, ticking=not os.environ.get("BENCH_NO_PROBE"))
    if os.environ.get("BENCH_STALL_TRACE"):
        floor = float(os.environ["BENCH_STALL_TRACE"]) / 1e3
        threading.Thread(
            target=watch_stalls, args=(probe, threading.get_ident(), floor), daemon=True,
        ).start()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    try:
        while True:
            parts = (await reader.readline()).decode().split()
            if not parts or parts[0] == "quit":
                break
            if parts[0] == "cpu":
                print(f"CPU {time.process_time_ns()}", flush=True)
            elif parts[0] == "loop":
                print(f"LOOP {time.thread_time_ns()}", flush=True)
            elif parts[0] == "stops":
                print(f"STOPS {json.dumps(probe.take())}", flush=True)
            elif parts[0] == "heap":
                print(f"HEAP {json.dumps(heap_census())}", flush=True)
            elif parts[0] == "freeze":  # exploration: settle the heap once more, now
                began = time.perf_counter()
                freed = gc.collect()
                gc.freeze()
                spent = (time.perf_counter() - began) * 1e3
                print(f"FROZE {json.dumps([freed, spent, gc.get_freeze_count()])}", flush=True)
            elif parts[0] == "gctime":  # exploration: collections timed five times each
                spans = {}
                for gen in (2, 1, 0):
                    took = []
                    for _ in range(5):
                        began = time.perf_counter()
                        gc.collect(gen)
                        took.append(round((time.perf_counter() - began) * 1e3, 3))
                    spans[gen] = took
                spans["threads"] = threading.active_count()
                spans["tracked"] = len(gc.get_objects())
                print(f"GCTIME {json.dumps(spans)}", flush=True)
            elif parts[0] == "mods":  # exploration: the modules loaded so far
                print(f"MODS {json.dumps(sorted(sys.modules))}", flush=True)
            elif parts[0] == "link" and len(parts) == 3:
                spans = await asyncio.to_thread(_time_links, parts[1], int(parts[2]))
                print(f"LINK {json.dumps(spans)}", flush=True)
            else:
                print(f"ERROR unknown command: {' '.join(parts)}", flush=True)
    finally:
        await SERVER.stop_async()


def main() -> None:
    """Run the benchmark daemon until ``quit`` or EOF on stdin."""
    asyncio.run(_serve(_parse()))


if __name__ == "__main__":
    main()
