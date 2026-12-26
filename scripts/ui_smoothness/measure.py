#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Measure how smooth the KISS Sorcar chat page is: shifts, jumps, pops, frame pacing, idle work.

The harness serves the real chat page of a source tree over a fake
daemon, drives it in headless Chromium the way a user does (mouse and
keyboard on a 1440x900 desktop; touch on a 390x844 phone) through the
scripted scenarios S1 to S12 (and S2F, the stream of S2 read as the
full transcript), and reports per scenario and profile the layout
shifts, the jumps of a fixed set of anchor elements, the pops (what is
drawn, or gone, from one frame to the next), the pacing of the
animation frames and the work of the main thread.  Animations stay on.
Every scenario is repeated and the median is reported; the spread of
the repetitions is the noise floor of that scenario.

Usage::

    PYTHONPATH=TREE/src:TREE/projects python scripts/ui_smoothness/measure.py \\
        --tree TREE --out RESULT.json [--scenario S2] [--profile phone] [--repeat 3] \\
        [--slowdown 6]
    python scripts/ui_smoothness/measure.py --show RESULT.json
    python scripts/ui_smoothness/measure.py --compare BEFORE.json AFTER.json

``--tree`` is the checkout whose page is measured (its ``src/kiss`` is
imported, so the harness of one checkout can measure another one).
``--scenario`` and ``--profile`` may be repeated; without them every
scenario runs on every profile it applies to.  ``--slowdown N`` runs
the page on a processor N times slower than this machine's, which is
what a phone has: a page can show jumps there that a fast machine
draws in one frame.

The result file has, per scenario and profile, the median and spread
of every metric (``report.py`` lists them), the worst shifts and jumps
and the largest pops with their elements, and every repetition.
``--show`` prints the tables of a result file again, ``--compare`` the
change between two of them.  A result file also carries a digest of
the harness files that decide what is measured (``harness``) and the
slowdown; ``--compare`` says so when its two files differ in one of
them, because their numbers were measured in different ways.  The exit
status is 1 when a scenario could not run.

The files: ``scenarios.py`` (what the user does), ``session.py`` (the
page, the browser, the user's hands), ``daemon.js`` (the fake daemon),
``probes.js`` (the measurements inside the page), ``report.py`` (the
numbers and tables).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Playwright, sync_playwright

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from ui_smoothness import report, scenarios  # noqa: E402
from ui_smoothness.session import PROFILES, Session, serve_page  # noqa: E402

# The files that decide what is measured (the others only print it).
MEASURING = ("probes.js", "daemon.js", "session.py", "scenarios.py")


def harness_version() -> str:
    """Return a digest of the harness files that decide what is measured.

    A result file carries it as ``harness``.  The numbers of two files
    with different digests were measured in different ways (another
    script of a scenario, another fake daemon, another probe), so
    ``--compare`` says so instead of letting them pass as a change of
    the page.
    """
    digest = hashlib.sha256()
    for name in MEASURING:
        digest.update((SCRIPTS / "ui_smoothness" / name).read_bytes())
    return digest.hexdigest()[:12]


def run_once(
    playwright: Playwright, url: str, scenario: scenarios.Scenario, profile: str,
    slowdown: float = 1,
) -> dict[str, Any]:
    """Run *scenario* once on *profile* in a fresh browser and return its metrics.

    Args:
        playwright: The running Playwright.
        url: The page (``serve_page``).
        scenario: What the user does.
        profile: ``"desktop"`` or ``"phone"``.
        slowdown: How many times slower the page's processor is than this machine's.

    Returns:
        What ``report.summarize`` returns, with the machine's load
        where available and the idle metrics of a scenario that ends
        idle among the numbers, plus the page's uncaught errors.
    """
    session = Session(
        playwright, url, profile, from_load=scenario.from_load, storage=scenario.storage,
        slowdown=slowdown,
    )
    try:
        scenario.run(session)
        run = report.summarize(*session.end(scenario.round_trip))
        if hasattr(os, "getloadavg"):
            run["numbers"]["load_pct"] = round(100 * os.getloadavg()[0] / (os.cpu_count() or 1))
        if scenario.idle:
            run["numbers"].update(session.idle())
        run["page_errors"] = session.errors
        return run
    finally:
        session.close()


def measure(
    tree: Path, names: list[str], profiles: list[str], repeat: int, slowdown: float = 1
) -> dict[str, Any]:
    """Measure the chat page of *tree*.

    Args:
        tree: The source tree whose page is served.
        names: Scenario names (``"S1"`` ...); empty means all.
        profiles: Profile names (``"desktop"``, ``"phone"``); empty means all.
        repeat: Repetitions per scenario and profile.
        slowdown: How many times slower the page's processor is than this machine's.

    Returns:
        The result file's content.  A scenario that failed on a profile
        (an element it needs is gone) has ``error`` in place of numbers.
    """
    server, url = serve_page(tree)
    results: list[dict[str, Any]] = []
    try:
        with sync_playwright() as playwright:
            for scenario in scenarios.SCENARIOS:
                if names and scenario.name not in names:
                    continue
                for profile in scenario.profiles:
                    if profiles and profile not in profiles:
                        continue
                    result: dict[str, Any] = {
                        "scenario": scenario.name, "title": scenario.title, "profile": profile,
                    }
                    started = time.monotonic()
                    try:
                        runs = [
                            run_once(playwright, url, scenario, profile, slowdown)
                            for _ in range(repeat)
                        ]
                        result.update(report.combine(runs), runs=runs)
                    except Exception as error:  # noqa: BLE001 - one scenario must not end the run
                        result["error"] = f"{type(error).__name__}: {error}".splitlines()[0]
                    results.append(result)
                    print(
                        f"{scenario.name} {profile}: "
                        + (result.get("error") or f"{time.monotonic() - started:.0f} s"),
                        file=sys.stderr,
                    )
    finally:
        server.shutdown()
    return {
        "tree": str(tree), "repeat": repeat, "slowdown": slowdown,
        "harness": harness_version(), "results": results,
    }


def main(argv: list[str] | None = None) -> None:
    """Run the command line (see the module docstring)."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--tree", type=Path, help="source tree whose chat page is measured")
    parser.add_argument("--out", type=Path, help="result file (JSON) to write")
    parser.add_argument(
        "--scenario", action="append", default=[],
        choices=[scenario.name for scenario in scenarios.SCENARIOS],
        help="scenario to run (repeatable; default: all)",
    )
    parser.add_argument(
        "--profile", action="append", default=[], choices=sorted(PROFILES),
        help="profile to run (repeatable; default: both)",
    )
    parser.add_argument("--repeat", type=int, default=3, help="repetitions (default: 3)")
    parser.add_argument(
        "--slowdown", type=float, default=1, metavar="N",
        help="run the page on a processor N times slower than this machine's (default: 1)",
    )
    parser.add_argument(
        "--show", type=Path, metavar="RESULT",
        help="print the tables of a result file and exit",
    )
    parser.add_argument(
        "--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
        help="print the change between two result files and exit",
    )
    args = parser.parse_args(argv)
    if args.compare:
        before, after = (json.loads(path.read_text()) for path in args.compare)
        print(report.compare(before, after))
        return
    if args.show:
        result = json.loads(args.show.read_text())
    else:
        if not args.tree or not args.out:
            parser.error("--tree and --out are required (or --show, or --compare)")
        result = measure(args.tree, args.scenario, args.profile, args.repeat, args.slowdown)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
    print(report.table(result["results"]))
    print()
    print(report.offenders(result["results"]))
    if any("error" in entry for entry in result["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
