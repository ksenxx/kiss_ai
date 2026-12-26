# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Summarise and compare results of the transport benchmark (:mod:`run_bench`).

Every run is reduced to a few *path metrics*, one set for the direct
path (a page or a local client and its daemon) and one for the path
across a machine link (a page of one daemon watching a tab of another)::

    rr_p50_ms, rr_p95_ms        request / reply round trips
    paced_p50_ms, paced_p95_ms  one-way delivery latency of a paced stream
    flood_events_per_s          events per second of a flood, delivered completely
    replay_ms                   opening a long chat, the whole transcript
    lazy_ms                     opening a long chat, its first piece
    cpu_us_per_event            the daemons' CPU time per streamed event
    wire_bytes_per_event        bytes per streamed event on a hop that crosses a network
    replay_wire_mb              megabytes of a whole transcript on such a hop
    connect_p50_ms              connection set-up to the first reply

Each is the geometric mean over the workloads of its kind, so one
workload cannot hide another.  Bytes are counted on the hops that cross
a network in production (a page behind TLS, the link between two
daemons); what a daemon sends over loopback is listed per workload but
is no cost.

Usage::

    uv run python scripts/transport_bench/report.py base1.json base2.json base3.json
    uv run python scripts/transport_bench/report.py base*.json --candidate new*.json

The first form prints the path metrics of the runs and their spread (the
noise floor: the spread of the runs divided by their median).  The second
compares the median of the candidate's runs with the median of the
baseline's, says which path metrics are better or worse beyond the noise
floor, checks the goal (twice the flood and replay throughput, 30% lower
p95 latency, nothing worse) and, with ``--markdown FILE``, writes one
table per pair of parties with every metric of every workload.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

PATH_OF = {
    "page-ws": "direct", "page-wss": "direct", "local": "direct", "browser": "direct",
    "link": "link", "browser-link": "link",
}
"""The path a pair of parties measures."""

NETWORK_BYTES = {"page-wss": "wire_bytes_per_event", "link": "link_bytes_per_event",
                 "browser-link": "link_bytes_per_event"}
"""The pairs with a hop that crosses a network, and the stream metric that counts its bytes."""

NETWORK_REPLAY = {"page-wss": "wire_mb", "link": "link_mb", "browser-link": "link_mb"}
"""The same for a replayed transcript."""

HIGHER_IS_BETTER = frozenset({"flood_events_per_s", "events_per_s", "mb_per_s"})
"""Metrics where more is better; every other metric is a cost."""

GOAL = {"flood_events_per_s": 2.0, "replay_ms": 0.5, "rr_p95_ms": 0.7, "paced_p95_ms": 0.7}
"""The goal: the candidate's path metric over the baseline's, at least (throughput) or at most."""

SHOWN = {
    "connect": ["p50_ms", "p95_ms"],
    "rr": ["p50_ms", "p95_ms", "cpu_us"],
    "stream": ["lat_p50_ms", "lat_p95_ms", "events_per_s", "mb_per_s", "cpu_us_per_event",
               "wire_bytes_per_event", "link_bytes_per_event"],
    "replay": ["ms", "mb_per_s", "cpu_ms", "wire_mb", "link_mb"],
}
"""The metrics of a workload that the per-pair tables list, by the workload's kind."""


def geomean(values: list[float]) -> float:
    """Return the geometric mean of *values* (``nan`` for none)."""
    if not values:
        return math.nan
    return math.exp(statistics.fmean(math.log(value) for value in values))


def path_metrics(run: dict[str, Any]) -> dict[str, float]:
    """Reduce one run's workloads to its path metrics, named ``<path>/<metric>``."""
    found: dict[str, list[float]] = {}

    def add(path: str, name: str, value: float) -> None:
        found.setdefault(f"{path}/{name}", []).append(value)

    for key, got in run["workloads"].items():
        kind, pair, *rest = key.split("/")
        path = PATH_OF[pair]
        if kind == "connect":
            add(path, "connect_p50_ms", got["p50_ms"])
        elif kind == "rr":
            add(path, "rr_p50_ms", got["p50_ms"])
            add(path, "rr_p95_ms", got["p95_ms"])
        elif kind == "stream":
            add(path, "cpu_us_per_event", got["cpu_us_per_event"])
            if pair in NETWORK_BYTES:
                add(path, "wire_bytes_per_event", got[NETWORK_BYTES[pair]])
            if rest[0].startswith("paced"):
                add(path, "paced_p50_ms", got["lat_p50_ms"])
                add(path, "paced_p95_ms", got["lat_p95_ms"])
            else:
                add(path, "flood_events_per_s", got["events_per_s"])
        elif rest[0].endswith("lazy"):
            add(path, "lazy_ms", got["ms"])
        else:
            add(path, "replay_ms", got["ms"])
            if pair in NETWORK_REPLAY:
                add(path, "replay_wire_mb", got[NETWORK_REPLAY[pair]])
    return {name: geomean(values) for name, values in sorted(found.items())}


def medians(runs: list[dict[str, float]]) -> dict[str, float]:
    """Return the per-metric median of several runs' metrics."""
    return {name: statistics.median(run[name] for run in runs) for name in runs[0]}


def noise_floor(runs: list[dict[str, float]]) -> dict[str, float]:
    """Return every metric's noise floor: the spread of *runs* over their median."""
    return {
        name: (max(run[name] for run in runs) - min(run[name] for run in runs))
        / statistics.median(run[name] for run in runs)
        for name in runs[0]
    }


def verdict(name: str, base: float, cand: float, noise: float) -> str:
    """Say whether *cand* is ``better``, ``worse`` or ``equal`` to *base* beyond *noise*."""
    change = (cand - base) / base
    if abs(change) <= noise:
        return "equal"
    more_is_better = name.rsplit("/", 1)[-1] in HIGHER_IS_BETTER
    return "better" if (change > 0) == more_is_better else "worse"


def goal_lines(base: dict[str, float], cand: dict[str, float]) -> list[str]:
    """Check the goal on both paths; one line per target, ``PASS`` or ``FAIL``."""
    lines = []
    for path in ("direct", "link"):
        for name, target in GOAL.items():
            ratio = cand[f"{path}/{name}"] / base[f"{path}/{name}"]
            met = ratio >= target if name in HIGHER_IS_BETTER else ratio <= target
            bound = f">= {target}" if name in HIGHER_IS_BETTER else f"<= {target}"
            lines.append(f"{'PASS' if met else 'FAIL'} {path}/{name}: x{ratio:.2f} (goal {bound})")
    return lines


def workload_medians(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Return every workload's per-metric median over the runs that have it."""
    keys = [key for key in runs[0]["workloads"] if all(key in run["workloads"] for run in runs)]
    return {key: medians([run["workloads"][key] for run in runs]) for key in keys}


def pair_tables(base: list[dict[str, Any]], cand: list[dict[str, Any]]) -> str:
    """Render one Markdown table per pair of parties: every workload metric of both."""
    before, after = workload_medians(base), workload_medians(cand)
    out = []
    for pair in PATH_OF:
        rows = []
        for key, got in before.items():
            kind, its_pair, *rest = key.split("/")
            if its_pair != pair or key not in after:
                continue
            for metric in SHOWN[kind]:
                if metric not in got:
                    continue
                old, new = got[metric], after[key][metric]
                change = f"{(new - old) / old * 100:+.0f}%" if old else "n/a"
                name = f"{kind} {'/'.join(rest)}"
                rows.append(f"| {name} | {metric} | {old:.4g} | {new:.4g} | {change} |")
        if rows:
            out += [f"### {pair} ({PATH_OF[pair]} path)", "",
                    "| workload | metric | baseline | candidate | change |",
                    "|---|---|---:|---:|---:|", *rows, ""]
    return "\n".join(out)


def main() -> None:
    """Print the path metrics of the baseline runs, or compare a candidate's with them."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("baseline", nargs="+", help="results of the baseline's runs")
    ap.add_argument("--candidate", nargs="*", default=[], help="results of the candidate's runs")
    ap.add_argument("--noise", default="",
                    help="JSON file of noise floors (default: the baseline's)")
    ap.add_argument("--markdown", default="", help="write the per-pair tables to this file")
    ap.add_argument("--json", default="", help="write the path metrics to this file")
    ns = ap.parse_args()
    base_runs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in ns.baseline]
    cand_runs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in ns.candidate]
    base_metrics = [path_metrics(run) for run in base_runs]
    base = medians(base_metrics)
    noise = (json.loads(Path(ns.noise).read_text(encoding="utf-8")) if ns.noise
             else noise_floor(base_metrics))
    if not cand_runs:
        for name, value in base.items():
            print(f"{name:32s} {value:12.4g}   noise {noise[name] * 100:5.1f}%")
        if ns.json:
            Path(ns.json).write_text(json.dumps({"metrics": base, "noise": noise}, indent=1),
                                     encoding="utf-8")
        return
    cand = medians([path_metrics(run) for run in cand_runs])
    worse = []
    for name, value in base.items():
        if name not in cand:
            continue
        how = verdict(name, value, cand[name], noise[name])
        worse += [name] if how == "worse" else []
        print(f"{name:32s} {value:12.4g} -> {cand[name]:12.4g}  x{cand[name] / value:5.2f}  "
              f"noise {noise[name] * 100:5.1f}%  {how}")
    print("\n".join(goal_lines(base, cand)))
    print(f"{'PASS' if not worse else 'FAIL'} nothing worse beyond noise"
          + (f": {', '.join(worse)}" if worse else ""))
    if ns.json:
        Path(ns.json).write_text(json.dumps({"metrics": cand, "noise": noise}, indent=1),
                                 encoding="utf-8")
    if ns.markdown:
        Path(ns.markdown).write_text(pair_tables(base_runs, cand_runs), encoding="utf-8")


if __name__ == "__main__":
    main()
