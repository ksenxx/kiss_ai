# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Benchmark the wire paths of KISS Sorcar between every pair of parties.

Starts two real ``kiss-web`` daemons in homes of their own
(:mod:`harness`: ``B`` runs the tasks, ``A`` has ``B`` registered as a
machine) and measures, per pair of parties (a page on loopback, a page
behind TLS, a local client, a page watching a tab across a machine
link, a headless Chromium page running the real ``transport.js``):

* interactive latency: connection set-up to the first reply, request /
  reply round trips, and the one-way delivery latency of a paced stream
  of events (from the moment the task hands an event to its printer to
  the moment the viewer's handler has it);
* throughput: events and megabytes per second of a flood of events
  delivered completely and in order, and the time to open a long chat;
* cost: the daemons' CPU time and the bytes they put on the wire, per
  event;
* stops: every time a daemon's event loop ran late by 10 ms or more
  (``bench_daemon.StopProbe``) and every collection of its garbage
  collector, per workload (``stops`` in the results), and from outside
  the longest time between two events of a stream at a viewer
  (``gap_max_ms``);
* page loads: the daemon's real page in Chromium until it is usable, a
  first load and a reload, with the time the daemon's event loop worked
  for it (:mod:`page_load`).

Usage (from the repository root; the benchmark needs ``node``, ``ss``
and, for the ``browser`` pairs, Playwright's Chromium)::

    uv run python scripts/transport_bench/run_bench.py --set dev --out results.json
    uv run python scripts/transport_bench/report.py baseline.json --candidate results.json

The workloads are in :mod:`workloads` (``dev``, ``heldout``, ``smoke``
for daemons that have just started; ``dev2``, ``heldout2`` for daemons
in their late life);
``--only`` keeps those whose name contains the given text.  The results
go to ``--out`` (default: ``transport_bench/results.json`` in the agents'
temp directory), the logs of every process to a ``logs`` directory
beside it.  With ``sudo`` at hand the benchmark raises its own priority
(and so that of every process it starts; ``--priority``), which steadies
the numbers on a busy machine, and before every workload it waits until
both daemons are idle.  ``--profile DIR`` samples the daemons of every
workload with Python's sampling profiler (``profiling.sampling``, which
needs ``sudo`` to attach) and leaves one collapsed-stack file per
workload and daemon in ``DIR``; a profiled run's numbers are not for
comparison.  ``--tree PARTY=DIR`` runs a party (daemon ``A``, daemon ``B``
or the viewers, ``clients``) from another checkout of the repository:
that one version still talks to another is shown by the ``smoke`` set
passing with an older checkout for one party at a time.  ``--src DIR``
measures the product code of the checkout ``DIR`` with this checkout's
benchmark scripts, and ``--cpus LIST`` keeps the benchmark and all its
processes on those processors (two benchmarks then run side by side).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from harness import MACHINE, PAIRS, PASSWORD, Bench, Daemon, Viewer, sent_since
from workloads import (
    SEEDS,
    SET_SEEDS,
    SETS,
    Age,
    BusyRoundTrips,
    Connect,
    LoadsUnderStream,
    PageLoads,
    Replay,
    RoundTrips,
    Stream,
    Workload,
)

from kiss.core.kiss_tmp import kiss_tmp_dir

STREAM_TIMEOUT = 300.0
"""Seconds a viewer may take to receive a stream."""

SAMPLES: dict[str, dict[str, list[float]]] = {}
"""The single measurements of the workloads that keep them (page loads), by workload name."""


def quantiles(spans_ns: list[int]) -> dict[str, float]:
    """Summarise nanosecond samples in milliseconds (nearest-rank percentiles)."""
    ordered = sorted(spans_ns)

    def rank(p: float) -> float:
        return ordered[max(0, math.ceil(p * len(ordered)) - 1)] / 1e6

    return {
        "p50_ms": rank(0.5), "p95_ms": rank(0.95), "p99_ms": rank(0.99),
        "mean_ms": statistics.fmean(ordered) / 1e6, "max_ms": ordered[-1] / 1e6,
    }


def median_of(reps: list[dict[str, float]]) -> dict[str, float]:
    """Return the per-metric median of the repetitions' results."""
    return {name: statistics.median(rep[name] for rep in reps) for name in reps[0]}


def involved(bench: Bench, pair: str) -> list[Daemon]:
    """Return the daemons an event of *pair* passes: ``B`` and, across the link, ``A``."""
    daemons = [bench.daemons["B"]]
    if PAIRS[pair].daemon == "A":
        daemons.append(bench.daemons["A"])
    return daemons


def run_connect(bench: Bench, work: Connect) -> dict[str, float]:
    """Time fresh connections of the pair, dial to first reply."""
    if PAIRS[work.pair].machine:
        return quantiles(bench.daemons["A"].link_spans(MACHINE, work.count))
    viewer = bench.viewer(work.pair)
    try:
        return quantiles(viewer.ask(300.0, op="connects", count=work.count)["spans"])
    finally:
        bench.close(viewer)


def run_round_trips(bench: Bench, work: RoundTrips) -> dict[str, float]:
    """Time the workload's round trips and the daemons' CPU per round trip."""
    viewer = bench.viewer(work.pair)
    daemons = involved(bench, work.pair)
    match = {"machine": work.cmd["machine"]} if "machine" in work.cmd else {}
    try:
        viewer.ask(op="open")
        ask = {"op": "rr", "cmd": work.cmd, "reply": work.reply, "match": match}
        viewer.ask(30.0, count=5, **ask)
        cpu = [daemon.cpu_ns() for daemon in daemons]
        answer = viewer.ask(600.0, count=work.count, **ask)
        cpu = [daemon.cpu_ns() - before for daemon, before in zip(daemons, cpu)]
    finally:
        bench.close(viewer)
    if answer["error"]:
        raise RuntimeError(f"{work.key}: the reply carried the error {answer['error']!r}")
    return {**quantiles(answer["spans"]), "cpu_us": sum(cpu) / work.count / 1e3}


def measure_stream(
    bench: Bench, work: Stream, viewers: list[Viewer], run_id: str,
) -> dict[str, float]:
    """Let the task stream *run_id* and measure its delivery to every viewer."""
    daemons = involved(bench, work.pair)
    bench.wait_for(f"{run_id}.armed")
    for viewer in viewers:
        viewer.ask(op="collect", id=run_id, n=work.n)
    cpu = [daemon.cpu_ns() for daemon in daemons]
    readings = [daemon.sent_bytes() for daemon in daemons]
    (bench.sea_dir / f"{run_id}.go").write_text("", encoding="utf-8")
    answers = [viewer.answer(STREAM_TIMEOUT) for viewer in viewers]
    cpu = [daemon.cpu_ns() - before for daemon, before in zip(daemons, cpu)]
    sent = [sent_since(before, daemon.sent_bytes()) for daemon, before in zip(daemons, readings)]
    if not all(answer["ordered"] for answer in answers):
        raise RuntimeError(f"{work.key}: events arrived out of order")
    seconds = max(answer["total"] for answer in answers) / 1e9
    spans = quantiles([span for answer in answers for span in answer["spans"]])
    gaps = quantiles([gap for answer in answers for gap in answer["gaps"]])
    metrics = {
        "lat_p50_ms": spans["p50_ms"], "lat_p95_ms": spans["p95_ms"],
        "lat_p99_ms": spans["p99_ms"], "lat_max_ms": spans["max_ms"],
        "gap_p99_ms": gaps["p99_ms"], "gap_max_ms": gaps["max_ms"],
        "events_per_s": work.n / seconds, "mb_per_s": work.n * work.size / seconds / 1e6,
        "cpu_us_per_event": sum(cpu) / work.n / 1e3,
        # The last hop reaches every viewer; the hop across the link, B -> A, is one stream.
        "wire_bytes_per_event": sent[-1] / (work.n * work.viewers),
    }
    if len(sent) > 1:
        metrics["link_bytes_per_event"] = sent[0] / work.n
    return metrics


def run_stream(bench: Bench, work: Stream, serial: int) -> dict[str, float]:
    """Run one task that streams the workload ``reps`` times; return the median metrics."""
    tab = f"bench-tab-{serial}"
    ids = [f"s{serial}r{rep}" for rep in range(work.reps)]
    params = [{"id": run_id, "n": work.n, "size": work.size, "rate": work.rate} for run_id in ids]
    (bench.sea_dir / "params.json").write_text(json.dumps(params), encoding="utf-8")
    viewers = [bench.viewer(work.pair) for _ in range(work.viewers)]
    reps = []
    try:
        for viewer in viewers:
            viewer.ask(120.0, op="open")
        viewers[0].tell(op="send", cmd=bench.run_command(work.pair, tab))
        for run_id in ids:
            reps.append(measure_stream(bench, work, viewers, run_id))
            if run_id == ids[-1]:
                ended = {"type": "status", "tabId": tab, "running": False}
                viewers[0].tell(op="await", match=ended)
            (bench.sea_dir / f"{run_id}.release").write_text("", encoding="utf-8")
        viewers[0].answer(120.0)
        viewers[0].tell(op="send", cmd={"type": "closeTab", "tabId": tab})
        time.sleep(0.3)
    finally:
        for run_id in ids:  # a task left waiting would hold its daemon for minutes
            (bench.sea_dir / f"{run_id}.go").touch()
            (bench.sea_dir / f"{run_id}.release").touch()
        for viewer in viewers:
            bench.close(viewer)
    return median_of(reps)


def run_replay(bench: Bench, work: Replay, serial: int) -> dict[str, float]:
    """Open the seeded chat ``reps`` times, each in a fresh tab; return the median metrics."""
    chat = bench.daemons["B"].chats[work.chat]
    daemons = involved(bench, work.pair)
    viewer = bench.viewer(work.pair)
    reps = []
    try:
        viewer.ask(120.0, op="open")
        for rep in range(work.reps):
            tab = f"replay-tab-{serial}-{rep}"
            cmd: dict[str, Any] = {
                "type": "resumeSession", "chatId": chat["chat"], "taskId": chat["task"],
                "tabId": tab, "lazy": work.lazy,
            }
            if PAIRS[work.pair].machine:
                cmd["machine"] = PAIRS[work.pair].machine
            cpu = [daemon.cpu_ns() for daemon in daemons]
            readings = [daemon.sent_bytes() for daemon in daemons]
            answer = viewer.ask(900.0, op="replay", cmd=cmd)
            cpu = [daemon.cpu_ns() - before for daemon, before in zip(daemons, cpu)]
            sent = [sent_since(before, daemon.sent_bytes())
                    for daemon, before in zip(daemons, readings)]
            viewer.tell(op="send", cmd={"type": "closeTab", "tabId": tab})
            time.sleep(0.3)
            reps.append({
                "ms": answer["ns"] / 1e6, "events": answer["events"],
                "mb": answer["chars"] / 1e6, "mb_per_s": answer["chars"] / answer["ns"] * 1e3,
                "cpu_ms": sum(cpu) / 1e6, "wire_mb": sent[-1] / 1e6,
                **({"link_mb": sent[0] / 1e6} if len(sent) > 1 else {}),
            })
    finally:
        bench.close(viewer)
    return median_of(reps)


def age_tasks(bench: Bench, work: Age, serial: int, lanes: list[tuple[str, Viewer]]) -> None:
    """Run the tasks of *work*, one per lane at a time, each lane going round its tabs."""
    ids = [f"age{serial}t{task}" for task in range(work.tasks)]
    params = [
        {"id": run_id, "n": work.n, "size": work.size, "rate": 0, "single": True}
        for run_id in ids
    ]
    (bench.sea_dir / "params.json").write_text(json.dumps(params), encoding="utf-8")
    for run_id in ids:  # nobody measures these streams: they start and end by themselves
        (bench.sea_dir / f"{run_id}.go").touch()
        (bench.sea_dir / f"{run_id}.release").touch()
    tabs_of_lane = max(1, work.tabs // len(lanes))
    for first in range(0, work.tasks, len(lanes)):
        busy = lanes[: work.tasks - first]
        for lane, (pair, viewer) in enumerate(busy):
            tab = f"age-tab-{serial}-{lane}-{first // len(lanes) % tabs_of_lane}"
            viewer.tell(op="send", cmd=bench.run_command(pair, tab))
            viewer.tell(op="await", match={"type": "status", "tabId": tab, "running": False})
        for _pair, viewer in busy:
            viewer.answer(300.0)
    for lane, (_pair, viewer) in enumerate(lanes):
        for tab in range(tabs_of_lane):
            closed = {"type": "closeTab", "tabId": f"age-tab-{serial}-{lane}-{tab}"}
            viewer.tell(op="send", cmd=closed)


def age_replays(bench: Bench, work: Age, serial: int, lanes: list[tuple[str, Viewer]]) -> None:
    """Open the long chat of *work* whole, three times in ten across the machine link."""
    chat = bench.daemons["B"].chats[work.chat]
    for rep in range(work.replays):
        pair, viewer = lanes[-1] if rep % 10 in (3, 6, 9) else lanes[0]
        tab = f"age-replay-{serial}-{rep}"
        cmd: dict[str, Any] = {
            "type": "resumeSession", "chatId": chat["chat"], "taskId": chat["task"],
            "tabId": tab, "lazy": False,
        }
        if PAIRS[pair].machine:
            cmd["machine"] = PAIRS[pair].machine
        viewer.ask(900.0, op="replay", cmd=cmd)
        viewer.tell(op="send", cmd={"type": "closeTab", "tabId": tab})
        time.sleep(0.3)


def run_age(bench: Bench, work: Age, serial: int) -> dict[str, float]:
    """Let both daemons live through the tasks and the replays of *work*; return what it took.

    The last lane's viewer is a page of ``A`` whose tabs run on ``B``
    across the machine link; the other lanes are pages of ``B``.
    """
    pairs = ["page-ws"] * (work.watchers - 1) + ["link"]
    lanes = [(pair, bench.viewer(pair)) for pair in pairs]
    began = time.monotonic()
    try:
        for _pair, viewer in lanes:
            viewer.ask(120.0, op="open")
        steps = [age_tasks, age_replays]
        for step in reversed(steps) if work.replays_first else steps:
            step(bench, work, serial, lanes)
        time.sleep(0.3)
    finally:
        for _pair, viewer in lanes:
            bench.close(viewer)
    return {
        "seconds": time.monotonic() - began, "tasks": work.tasks, "replays": work.replays,
        **{f"rss_mb_{name}": daemon.rss_kb() / 1024 for name, daemon in bench.daemons.items()},
    }


def daemon_clocks(daemon: Daemon) -> tuple[int, int, int]:
    """Return the time now and *daemon*'s loop time and CPU time so far, in nanoseconds."""
    return time.monotonic_ns(), daemon.loop_ns(), daemon.cpu_ns()


LOAD_KINDS = ("first", "reload1", "reload")
"""The loads of one browser context, in order: the first load, the reload right after the service
worker's install, and the reload after that (the steady state: ``reload``)."""


def run_page_loads(bench: Bench, work: PageLoads) -> dict[str, float]:
    """Time first loads and reloads of the page of ``B`` and the daemon's work for each.

    Every load starts on idle daemons.  A first load's share of the
    daemon's time includes what the page's new service worker fetched.
    The daemon's time for a load is what it used from the load's start
    until it was idle again, less what an idle daemon uses in as long
    (measured right before the load: the stop probe's timer, mostly).
    """
    daemon = bench.daemons["B"]
    url = bench.page_url(work.tls)
    password = PASSWORD if work.tls else ""
    loads: dict[str, list[dict[str, float]]] = {kind: [] for kind in LOAD_KINDS}
    loop_ns: dict[str, list[float]] = {kind: [] for kind in LOAD_KINDS}
    cpu_ns: dict[str, list[float]] = {kind: [] for kind in LOAD_KINDS}
    loader = bench.page_loader()
    try:
        for _ in range(work.count):
            for kind in LOAD_KINDS:
                bench.settle()
                idle = daemon_clocks(daemon)
                time.sleep(0.5)
                before = daemon_clocks(daemon)
                if kind == "first":
                    load = loader.ask(120.0, op="first", url=url, password=password)
                    load["worker"] = loader.ask(120.0, op="worker")["active"]
                else:
                    load = loader.ask(120.0, op="reload")
                bench.settle()
                after = daemon_clocks(daemon)
                loads[kind].append(load)
                share = (after[0] - before[0]) / (before[0] - idle[0])
                loop_ns[kind].append(after[1] - before[1] - share * (before[1] - idle[1]))
                cpu_ns[kind].append(after[2] - before[2] - share * (before[2] - idle[2]))
            loader.ask(60.0, op="close")
    finally:
        bench.close(loader)
    metrics: dict[str, float] = {}
    samples = SAMPLES.setdefault(work.key, {})
    for kind in LOAD_KINDS:
        usable = [load["usable"] for load in loads[kind]]
        samples[kind] = usable
        spans = quantiles([round(ms * 1e6) for ms in usable])
        metrics.update({
            f"{kind}_p50_ms": spans["p50_ms"], f"{kind}_p95_ms": spans["p95_ms"],
            f"{kind}_max_ms": spans["max_ms"],
            f"{kind}_loop_ms": statistics.median(loop_ns[kind]) / 1e6,
            f"{kind}_cpu_ms": statistics.median(cpu_ns[kind]) / 1e6,
            f"{kind}_worker": statistics.fmean(bool(load["worker"]) for load in loads[kind]),
        })
        for part in ("composer", "history", "dcl", "response_end", "requests", "transfer"):
            metrics[f"{kind}_{part}"] = statistics.median(load[part] for load in loads[kind])
    return metrics


def load_cycles(loader: Viewer, url: str, password: str, viewers: list[Viewer]) -> int:
    """Load the page of *url* (a first load, then a reload) until every viewer has answered."""
    count = 0
    while any(viewer.lines.empty() for viewer in viewers):
        loader.ask(120.0, op="first", url=url, password=password)
        loader.ask(120.0, op="worker")
        loader.ask(120.0, op="reload")
        loader.ask(60.0, op="close")
        count += 2
    return count


def run_loads_under_stream(bench: Bench, work: LoadsUnderStream, serial: int) -> dict[str, float]:
    """Stream to the viewers while the page of ``B`` is loaded over and over; return the gaps."""
    tab = f"bench-tab-{serial}"
    run_id = f"s{serial}r0"
    params = [{"id": run_id, "n": work.n, "size": work.size, "rate": work.rate}]
    (bench.sea_dir / "params.json").write_text(json.dumps(params), encoding="utf-8")
    viewers = [bench.viewer(work.pair) for _ in range(work.viewers)]
    loader = bench.page_loader()
    password = PASSWORD if work.tls else ""
    try:
        for viewer in viewers:
            viewer.ask(120.0, op="open")
        # Chromium is up and the page's files are in the daemon's caches before the stream starts.
        loader.ask(120.0, op="first", url=bench.page_url(work.tls), password=password)
        loader.ask(60.0, op="close")
        viewers[0].tell(op="send", cmd=bench.run_command(work.pair, tab))
        bench.wait_for(f"{run_id}.armed")
        for viewer in viewers:
            viewer.ask(op="collect", id=run_id, n=work.n)
        (bench.sea_dir / f"{run_id}.go").write_text("", encoding="utf-8")
        loads = load_cycles(loader, bench.page_url(work.tls), password, viewers)
        answers = [viewer.answer(STREAM_TIMEOUT) for viewer in viewers]
        viewers[0].tell(op="await", match={"type": "status", "tabId": tab, "running": False})
        (bench.sea_dir / f"{run_id}.release").write_text("", encoding="utf-8")
        viewers[0].answer(120.0)
        viewers[0].tell(op="send", cmd={"type": "closeTab", "tabId": tab})
        time.sleep(0.3)
    finally:
        (bench.sea_dir / f"{run_id}.go").touch()
        (bench.sea_dir / f"{run_id}.release").touch()
        bench.close(loader)
        for viewer in viewers:
            bench.close(viewer)
    if not all(answer["ordered"] for answer in answers):
        raise RuntimeError(f"{work.key}: events arrived out of order")
    spans = quantiles([span for answer in answers for span in answer["spans"]])
    gaps = quantiles([gap for answer in answers for gap in answer["gaps"]])
    return {
        "gap_max_ms": gaps["max_ms"], "gap_p99_ms": gaps["p99_ms"],
        "lat_p99_ms": spans["p99_ms"], "lat_max_ms": spans["max_ms"], "loads": loads,
    }


def run_busy_round_trips(bench: Bench, work: BusyRoundTrips, serial: int) -> dict[str, float]:
    """Time round trips of one tab while a task streams to another tab of the pair."""
    tab = f"bench-tab-{serial}"
    run_id = f"s{serial}r0"
    params = [{"id": run_id, "n": work.n, "size": work.size, "rate": work.rate}]
    (bench.sea_dir / "params.json").write_text(json.dumps(params), encoding="utf-8")
    watcher = bench.viewer(work.pair)
    asker = bench.viewer(work.pair)
    match = {"machine": work.cmd["machine"]} if "machine" in work.cmd else {}
    ask = {"op": "rr", "cmd": work.cmd, "reply": work.reply, "match": match, "count": 20}
    spans: list[int] = []
    try:
        watcher.ask(120.0, op="open")
        asker.ask(120.0, op="open")
        asker.ask(30.0, **ask)
        watcher.tell(op="send", cmd=bench.run_command(work.pair, tab))
        bench.wait_for(f"{run_id}.armed")
        watcher.ask(op="collect", id=run_id, n=work.n)
        (bench.sea_dir / f"{run_id}.go").write_text("", encoding="utf-8")
        while watcher.lines.empty():
            answer = asker.ask(600.0, **ask)
            if answer["error"]:
                raise RuntimeError(f"{work.key}: the reply carried the error {answer['error']!r}")
            spans += answer["spans"]
            time.sleep(0.02)
        stream = watcher.answer(STREAM_TIMEOUT)
        watcher.tell(op="await", match={"type": "status", "tabId": tab, "running": False})
        (bench.sea_dir / f"{run_id}.release").write_text("", encoding="utf-8")
        watcher.answer(120.0)
        watcher.tell(op="send", cmd={"type": "closeTab", "tabId": tab})
        time.sleep(0.3)
    finally:
        (bench.sea_dir / f"{run_id}.go").touch()
        (bench.sea_dir / f"{run_id}.release").touch()
        bench.close(watcher)
        bench.close(asker)
    if not stream["ordered"]:
        raise RuntimeError(f"{work.key}: events arrived out of order")
    gaps = quantiles(stream["gaps"])
    return {
        **quantiles(spans), "count": len(spans), "gap_max_ms": gaps["max_ms"],
        "events_per_s": work.n / (stream["total"] / 1e9),
    }


def run_workload(bench: Bench, work: Workload, serial: int) -> dict[str, float]:
    """Run one workload and return its metrics."""
    if isinstance(work, Connect):
        return run_connect(bench, work)
    if isinstance(work, RoundTrips):
        return run_round_trips(bench, work)
    if isinstance(work, Stream):
        return run_stream(bench, work, serial)
    if isinstance(work, Age):
        return run_age(bench, work, serial)
    if isinstance(work, PageLoads):
        return run_page_loads(bench, work)
    if isinstance(work, LoadsUnderStream):
        return run_loads_under_stream(bench, work, serial)
    if isinstance(work, BusyRoundTrips):
        return run_busy_round_trips(bench, work, serial)
    return run_replay(bench, work, serial)


def take_stops(bench: Bench) -> dict[str, Any]:
    """Return what the stop probe of each daemon noted since the last call.

    A daemon of an older checkout (``--tree``) has no probe and notes nothing.
    """
    noted: dict[str, Any] = {}
    for name, daemon in bench.daemons.items():
        try:
            noted[name] = daemon.stops()
        except RuntimeError:
            noted[name] = {"stops": [], "collections": []}
    return noted


PRIORITIES = {
    "fifo": ["chrt", "-f", "-p", "10"],
    "nice": ["renice", "-n", "-20", "-p"],
}
"""The command that raises a process's priority, by the name of ``--priority``."""


def raise_priority(how: str) -> bool:
    """Raise the priority of this process, and so of every child it starts; say whether it did.

    ``fifo`` is the real-time class (nothing of the machine's other work
    pre-empts the benchmark), ``nice`` the highest ordinary priority;
    both need ``sudo`` without a password, and without it the benchmark
    runs at the priority it was started with.
    """
    if how not in PRIORITIES:
        return False
    done = subprocess.run(
        ["sudo", "-n", *PRIORITIES[how], str(os.getpid())], capture_output=True, check=False,
    )
    return done.returncode == 0


def start_profiles(bench: Bench, work: Workload, where: Path) -> list[subprocess.Popen[bytes]]:
    """Attach a sampling profiler to every daemon *work* passes; its stacks go to *where*."""
    where.mkdir(parents=True, exist_ok=True)
    name = work.key.replace("/", "_")
    return [
        subprocess.Popen(
            ["sudo", "-n", sys.executable, "-m", "profiling.sampling", "attach", "-a",
             "--mode", "cpu", "-r", "4khz", "--collapsed",
             "-o", str(where / f"{name}-{daemon.name}.txt"), str(daemon.pid)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for daemon in involved(bench, getattr(work, "pair", "link"))
    ]


def stop_profiles(profilers: list[subprocess.Popen[bytes]]) -> None:
    """Interrupt the profilers, which write their stacks as they end."""
    for profiler in profilers:
        subprocess.run(["sudo", "-n", "pkill", "-INT", "-P", str(profiler.pid)], check=False)
    for profiler in profilers:
        profiler.wait(60)


def parse_cpus(text: str) -> set[int]:
    """Return the processors a list such as ``20-27,60-67`` names."""
    cpus: set[int] = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def terminated(signum: int, frame: object) -> None:
    """Turn a termination signal into an exit, so that the benchmark stops what it started."""
    raise SystemExit(128 + signum)


def main() -> None:
    """Run the chosen set of workloads and write the results."""
    signal.signal(signal.SIGTERM, terminated)
    default_out = kiss_tmp_dir() / "transport_bench" / "results.json"
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--set", choices=sorted(SETS), default="dev")
    ap.add_argument("--only", default="", help="run the workloads whose name contains this")
    ap.add_argument("--out", default=str(default_out),
                    help=f"raw results file (default: {default_out})")
    ap.add_argument("--priority", choices=[*PRIORITIES, "none"], default="nice")
    ap.add_argument("--profile", default="", help="directory for the daemons' sampled stacks")
    ap.add_argument("--tree", action="append", default=[], metavar="PARTY=DIR",
                    help="run a party (A, B or clients) from the checkout DIR: a mixed-version run")
    ap.add_argument("--src", default="", metavar="DIR",
                    help="measure the product code of the checkout DIR with these scripts")
    ap.add_argument("--cpus", default="", metavar="LIST",
                    help="the processors of the benchmark and its processes, e.g. 20-27,60-67")
    ap.add_argument("--no-probe", action="store_true",
                    help="run the daemons without the timer of their stop probe")
    ns = ap.parse_args()
    if ns.cpus:
        os.sched_setaffinity(0, parse_cpus(ns.cpus))
    trees = {party: Path(tree).resolve() for party, tree in (one.split("=", 1) for one in ns.tree)}
    out = Path(ns.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "set": ns.set, "priority": ns.priority if raise_priority(ns.priority) else "none",
        "load_before": os.getloadavg()[0],
        "trees": {party: str(tree) for party, tree in trees.items()},
        "src": ns.src, "cpus": ns.cpus, "probe": not ns.no_probe,
        "workloads": {}, "errors": {}, "stops": {}, "spans": {},
    }
    tmp = Path(tempfile.mkdtemp(prefix="run-", dir=out.parent))
    started = time.monotonic()
    src = Path(ns.src).resolve() if ns.src else None
    bench = Bench(
        tmp, out.parent / "logs", SET_SEEDS.get(ns.set, SEEDS), trees, src, not ns.no_probe,
    )
    results["remote_host"] = bench.remote_host
    try:
        results["stops"]["start"] = take_stops(bench)
        for serial, work in enumerate(SETS[ns.set]):
            if ns.only not in work.key:
                continue
            bench.settle()
            began = time.monotonic()
            wall = time.time()
            profilers = start_profiles(bench, work, Path(ns.profile)) if ns.profile else []
            try:
                metrics = run_workload(bench, work, serial)
            except (RuntimeError, TimeoutError, OSError, KeyError) as exc:
                results["errors"][work.key] = repr(exc)
                print(f"FAILED {work.key}: {exc!r}", flush=True)
                continue
            finally:
                stop_profiles(profilers)
                results["stops"][work.key] = take_stops(bench)
                results["spans"][work.key] = [wall, time.time()]
            results["workloads"][work.key] = metrics
            shown = " ".join(f"{name}={value:.4g}" for name, value in metrics.items())
            print(f"{work.key} [{time.monotonic() - began:.0f}s] {shown}", flush=True)
        results["rss_mb"] = {name: daemon.rss_kb() / 1024 for name, daemon in bench.daemons.items()}
    finally:
        bench.stop()
        shutil.rmtree(tmp, ignore_errors=True)
    results["samples"] = SAMPLES
    results["load_after"] = os.getloadavg()[0]
    results["seconds"] = time.monotonic() - started
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {out} ({results['seconds']:.0f}s, {len(results['errors'])} failed)", flush=True)


if __name__ == "__main__":
    main()
