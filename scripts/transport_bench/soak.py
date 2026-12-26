# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Soak two benchmark daemons for a while and record their resident memory.

    uv run python scripts/transport_bench/soak.py --minutes 20 --out soak.json

Every :data:`CYCLE_SECONDS` one cycle of :data:`CYCLE` starts: paced and
flooding streams to pages, a local client and across the machine link,
replays of a long chat, first loads and reloads of the page in Chromium
on loopback and behind TLS, and request / reply round trips.  A cycle
that ends early waits for the next start, so that two versions of the
product do the same work in the same time.  A thread reads both
daemons' resident set size every :data:`SAMPLE_SECONDS`.

The result file has ``rss`` (``[seconds, kB of A, kB of B]`` per
sample), ``cycles`` (per cycle: when it began, how long it took, and
what the stop probes noted: ``bench_daemon.StopProbe``), ``late`` (the
cycles that overran their slot) and ``errors``.  ``--src`` and
``--cpus`` are those of :mod:`run_bench`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from harness import MACHINE, Bench
from run_bench import parse_cpus, raise_priority, run_workload, take_stops
from workloads import SEEDS, PageLoads, Replay, RoundTrips, Stream, Workload

CYCLE_SECONDS = 75.0
"""Seconds from the start of one cycle to the start of the next."""

SAMPLE_SECONDS = 5.0
"""Seconds between two readings of the daemons' resident set size."""

CYCLE: list[Workload] = [
    Stream("page-ws", 2, n=600, size=400, rate=200, reps=1),
    Stream("link", 1, n=4000, size=300, reps=1),
    Replay("page-ws", 0, reps=1),
    PageLoads(tls=False, count=1),
    RoundTrips("page-ws", "history", "history", 50, {"type": "getHistory"}),
    Stream("page-wss", 1, n=2000, size=4096, reps=1),
    Stream("local", 1, n=4000, size=300, reps=1),
    Replay("link", 0, reps=1),
    PageLoads(tls=True, count=1),
    RoundTrips("link", "config", "configData", 50, {"type": "getConfig", "machine": MACHINE}),
]
"""The work of one cycle."""


def sample_rss(bench: Bench, began: float, rows: list[list[float]], done: threading.Event) -> None:
    """Append ``[seconds, kB of A, kB of B]`` to *rows* every few seconds until *done*."""
    while not done.wait(SAMPLE_SECONDS):
        rows.append([
            time.monotonic() - began,
            bench.daemons["A"].rss_kb(), bench.daemons["B"].rss_kb(),
        ])


def run_cycle(bench: Bench, cycle: int, errors: list[str]) -> None:
    """Run the workloads of one cycle; a failed one is noted in *errors*."""
    for index, work in enumerate(CYCLE):
        try:
            run_workload(bench, work, cycle * 100 + index)
        except (RuntimeError, TimeoutError, OSError, KeyError) as exc:
            errors.append(f"cycle {cycle} {work.key}: {exc!r}"[:400])


def main() -> None:
    """Soak the daemons and write what was recorded."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default="", metavar="DIR")
    ap.add_argument("--cpus", default="", metavar="LIST")
    ap.add_argument("--no-probe", action="store_true")
    ns = ap.parse_args()
    if ns.cpus:
        os.sched_setaffinity(0, parse_cpus(ns.cpus))
    raise_priority("nice")
    out = Path(ns.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="soak-", dir=out.parent))
    src = Path(ns.src).resolve() if ns.src else None
    bench = Bench(tmp, out.parent / "logs", SEEDS[:1], None, src, not ns.no_probe)
    began = time.monotonic()
    result: dict[str, Any] = {
        "src": ns.src, "minutes": ns.minutes, "cycle_seconds": CYCLE_SECONDS,
        "probe": not ns.no_probe, "rss": [], "cycles": [], "late": [], "errors": [],
    }
    done = threading.Event()
    sampler = threading.Thread(
        target=sample_rss, args=(bench, began, result["rss"], done), daemon=True,
    )
    sampler.start()
    try:
        cycle = 0
        while time.monotonic() - began < ns.minutes * 60:
            started = time.monotonic()
            run_cycle(bench, cycle, result["errors"])
            took = time.monotonic() - started
            result["cycles"].append(
                {"began": started - began, "seconds": took, "stops": take_stops(bench)})
            if took > CYCLE_SECONDS:
                result["late"].append(cycle)
            print(f"cycle {cycle}: {took:.0f}s rss A {bench.daemons['A'].rss_kb() // 1024} MB "
                  f"B {bench.daemons['B'].rss_kb() // 1024} MB", flush=True)
            cycle += 1
            time.sleep(max(0.0, started + CYCLE_SECONDS - time.monotonic()))
    finally:
        done.set()
        sampler.join()
        bench.stop()
        shutil.rmtree(tmp, ignore_errors=True)
    out.write_text(json.dumps(result), encoding="utf-8")
    print(f"wrote {out} ({len(result['cycles'])} cycles, {len(result['errors'])} errors)")


if __name__ == "__main__":
    main()
