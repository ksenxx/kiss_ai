# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Stops, tail latency and page loads of benchmark runs (:mod:`run_bench`), base against candidate.

    uv run python scripts/transport_bench/report2.py base1.json base2.json base3.json
    uv run python scripts/transport_bench/report2.py base*.json --candidate new*.json

Every run is reduced to *run metrics* (lower is better for each):

``stop_max_ms``       the longest stop of a daemon's event loop: how late the
                      stop probe's timer ran (``bench_daemon.StopProbe``)
``stops_20`` / ``stops_50``  stops of at least 20 ms and of at least 50 ms
``stop_ms_20``        the total time of the stops of at least 20 ms
``gc_max_ms`` / ``gc_full`` / ``gc_ms``  the longest collection of the garbage
                      collector, the number of full collections and the time
                      of all collections of a millisecond or more
``<path>/rr_p99_ms`` / ``<path>/rr_max_ms``  request / reply round trips
                      (geometric mean of the workloads' p99; the largest maximum),
                      those made while a task streams to another tab among them
``<path>/rr_idle_p99_ms`` / ``<path>/rr_busy_p99_ms``  the same for the round
                      trips on an idle daemon and for those beside a stream
``<path>/paced_p99_ms`` / ``<path>/paced_max_ms``  delivery latency of paced streams
``<path>/gap_max_ms`` the longest time between two events of a paced stream
                      at a viewer
``load/<where>/<kind>_p50_ms`` / ``_p95_ms``  the page until it is usable:
                      ``first`` load, ``reload`` (and ``reload1``, the reload
                      right after the service worker's install), on
                      ``loopback`` and behind ``tls``
``load/<where>/<kind>_loop_ms``  the daemon's event-loop time for one load
``loadgap_max_ms``    the longest gap of a stream while the page loads

The stops of both daemons count.  With a candidate the script prints the
median of each side's runs with the spread (smallest to largest run), the
ratio of the medians, and checks the goal of the second optimisation run.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from report import PATH_OF, geomean

GOAL_RATIO = {
    "stop_ms_20": 0.25, "direct/rr_p99_ms": 0.7, "link/rr_p99_ms": 0.7,
    **{f"load/{where}/{kind}_p50_ms": 0.75
       for where in ("loopback", "tls") for kind in ("first", "reload1", "reload")},
    **{f"load/{where}/{kind}_p95_ms": 0.65
       for where in ("loopback", "tls") for kind in ("first", "reload1", "reload")},
}
"""The goal's ratios: the candidate's median over the base's, at most."""

GOAL_LIMIT = {
    "stop_max_ms": 50.0, "direct/gap_max_ms": 40.0, "link/gap_max_ms": 40.0,
    "loadgap_max_ms": 30.0,
}
"""The goal's limits: the largest value of any candidate run stays below (stops) or at most."""


def stop_metrics(run: dict[str, Any]) -> dict[str, float]:
    """Return the stop and collector metrics of one run, over both daemons and all workloads."""
    late: list[float] = []
    collections: list[list[float]] = []
    for per_daemon in run["stops"].values():
        for noted in per_daemon.values():
            late += [stop[1] * 1e3 for stop in noted["stops"]]
            collections += noted["collections"]
    long = [ms for ms in late if ms >= 20]
    return {
        "stop_max_ms": max(late, default=0.0),
        "stops_20": len(long), "stops_50": sum(ms >= 50 for ms in late),
        "stop_ms_20": sum(long),
        "gc_max_ms": max((one[1] * 1e3 for one in collections), default=0.0),
        "gc_full": sum(one[2] == 2 for one in collections),
        "gc_ms": sum(one[1] * 1e3 for one in collections),
    }


def run_metrics(run: dict[str, Any]) -> dict[str, float]:
    """Reduce one run to its run metrics."""
    found: dict[str, list[float]] = {}
    largest: dict[str, float] = {}
    out = stop_metrics(run)
    for key, got in run["workloads"].items():
        kind, pair, *rest = key.split("/")
        if kind == "load":
            for name, value in got.items():
                if name.endswith(("_p50_ms", "_p95_ms", "_loop_ms")):
                    out[f"load/{pair}/{name}"] = value
        elif kind == "loadgap":
            largest["loadgap_max_ms"] = max(largest.get("loadgap_max_ms", 0.0), got["gap_max_ms"])
        elif kind in ("rr", "rrbusy"):
            path = PATH_OF[pair]
            family = "rr_idle_p99_ms" if kind == "rr" else "rr_busy_p99_ms"
            found.setdefault(f"{path}/rr_p99_ms", []).append(got["p99_ms"])
            found.setdefault(f"{path}/{family}", []).append(got["p99_ms"])
            largest[f"{path}/rr_max_ms"] = max(largest.get(f"{path}/rr_max_ms", 0.0), got["max_ms"])
            if kind == "rrbusy" and "paced" in rest[0]:
                full = f"{path}/gap_max_ms"
                largest[full] = max(largest.get(full, 0.0), got["gap_max_ms"])
        elif kind == "stream" and rest[0].startswith("paced"):
            path = PATH_OF[pair]
            found.setdefault(f"{path}/paced_p99_ms", []).append(got["lat_p99_ms"])
            for name, metric in (("paced_max_ms", "lat_max_ms"), ("gap_max_ms", "gap_max_ms")):
                full = f"{path}/{name}"
                largest[full] = max(largest.get(full, 0.0), got[metric])
    out.update({name: geomean(values) for name, values in found.items()})
    out.update(largest)
    return out


def summary(runs: list[dict[str, float]]) -> dict[str, tuple[float, float, float]]:
    """Return per metric the median, the smallest and the largest value of *runs*."""
    names = [name for name in runs[0] if all(name in run for run in runs)]
    return {
        name: (statistics.median(run[name] for run in runs),
               min(run[name] for run in runs), max(run[name] for run in runs))
        for name in names
    }


def goal_lines(
    base: dict[str, tuple[float, float, float]], cand: dict[str, tuple[float, float, float]],
) -> list[tuple[str, bool, str]]:
    """Return the goal's lines that the metrics of *cand* allow to check: name, met, why."""
    lines = []
    for name, limit in GOAL_LIMIT.items():
        if name in cand:
            worst = cand[name][2]
            met = worst < limit if name == "stop_max_ms" else worst <= limit
            lines.append((name, met, f"largest run {worst:.1f} ms, limit {limit:.0f} ms"))
    for name, ratio in GOAL_RATIO.items():
        if name in cand and name in base:
            got = cand[name][0] / base[name][0] if base[name][0] else 0.0
            lines.append((name, got <= ratio, f"x{got:.2f} of the base, at most x{ratio:.2f}"))
    return lines


def load_runs(paths: list[str]) -> list[dict[str, float]]:
    """Return the run metrics of the result files *paths*."""
    return [run_metrics(json.loads(Path(path).read_text(encoding="utf-8"))) for path in paths]


def shown(value: tuple[float, float, float]) -> str:
    """Format a median with its spread."""
    return f"{value[0]:9.2f} ({value[1]:.2f}..{value[2]:.2f})"


def main() -> None:
    """Print the run metrics of the given runs, and the comparison with ``--candidate``."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base", nargs="+", help="result files of the base tree")
    ap.add_argument("--candidate", nargs="+", default=[], help="result files of the candidate")
    ap.add_argument("--json", default="", help="also write the summaries to this file")
    ns = ap.parse_args()
    base = summary(load_runs(ns.base))
    cand = summary(load_runs(ns.candidate)) if ns.candidate else {}
    for name, value in base.items():
        line = f"{name:34s} {shown(value)}"
        if name in cand:
            ratio = cand[name][0] / value[0] if value[0] else float("nan")
            line += f"  ->  {shown(cand[name])}  x{ratio:.2f}"
        print(line)
    lines = goal_lines(base, cand)
    for name, met, why in lines:
        print(f"{'MET   ' if met else 'NOT MET'} {name}: {why}")
    if ns.json:
        Path(ns.json).write_text(json.dumps({
            "base": base, "candidate": cand,
            "goal": [{"name": name, "met": met, "why": why} for name, met, why in lines],
        }, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
