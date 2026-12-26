# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Numbers and tables of the UI smoothness harness.

``summarize`` turns the raw records of one run (``probes.js``) into its
metrics, ``combine`` reduces the repetitions of a scenario to their
median and spread, ``table`` and ``offenders`` print a result file and
``compare`` prints the difference of two.

The metrics of a run (all per scenario and profile):

==================  ========================================================
``cls``             sum of the layout shifts without recent input
``shifts``          how many of them
``cls_after_input`` the same sum for shifts within 500 ms of a press or key
``jump_frames``     frames in which an anchor moved by more than 1px, the
                    scenario did not move it, and the transitions and
                    animations that run do not account for the move:
                    none of them can move that anchor along that axis,
                    or not that far (``probes.js``)
``jumps``           anchors that moved so, summed over those frames
``jump_max_px``     the largest such move
``pops``            elements of at least 24x24 px in the window that are
                    drawn in one frame and not in the next, or the
                    reverse, at full opacity, with nothing that carries
                    them in or out (``POPS_RULE``, ``probes.js``)
``line_frames``     frames in which the line under the reader's eye changed
                    (only while a scenario says the reader scrolled up)
``gap_frames``      frames in which a reader kept at the newest line was not
                    at the end of the transcript
``reversals``       frames in which that reader was moved backwards
``frame_*``         intervals between animation frames: median, 95th and
                    99th percentile, maximum; ``late_20`` and ``late_50``
                    count the intervals over 20 ms and over 50 ms
``long_frames``     long-animation-frame entries, ``blocked_ms`` their
                    blocking time; ``long_tasks`` and ``task_blocked_ms``
                    the same from longtask entries (time over 50 ms)
``layouts`` ...     work of the main thread during the scenario (CDP
                    ``Performance.getMetrics``): ``layouts`` and
                    ``style_recalcs`` count the passes, ``layout_ms``,
                    ``style_ms``, ``script_ms`` and ``task_ms`` are the
                    milliseconds spent; ``script_ms`` is the page's own,
                    without the probes' time
``residue``         anchors that are not back where they began (scenarios
                    that undo everything they do)
``probe_ms``        the time the probes themselves took, ``probe_max_ms``
                    their slowest frame: the harness's own share
``idle_*``          three idle seconds after the scenario: frames drawn,
                    main-thread frames, layouts, style recalculations,
                    script milliseconds (the caret of a focused text
                    field blinks twice a second: six frames)
``load_pct``        the machine's one-minute load average when the run
                    ended, as a percentage of its cores
==================  ========================================================

Shifts and jumps are the same from run to run.  The pacing of the
frames, the times and, with the number of frames drawn, the counts of
layouts and style recalculations follow the machine's load (``PACED``,
``BUSY_PCT``, ``SHARE``).  Pops are the same from run to run where a
press brings them; what a stream replaces as it arrives pops in more
or fewer frames, and the spread of the repetitions says by how many.

A result that carries ``error`` instead of numbers is a scenario that
could not run on that profile; the tables list it as failed.  A run
whose page threw an uncaught error (``page_errors`` of the run) is
listed under the tables too: the page, or the probes in it, did not
work as measured, and the numbers of such a run are not to be trusted.
"""

from __future__ import annotations

import statistics
from typing import Any

# Records kept per run in the result file, worst first.
WORST = 12
# Pops kept per run in the result file and listed per scenario, largest first.
LARGEST = 5

# What a pop is, for the report.
POPS_RULE = (
    "an element that shows at least 24x24 px in the window and is drawn in one frame and not"
    " in the next (left) or the reverse (appeared), with nothing that brings it in or out:"
    " no fade that shows it below full opacity in the frame it is seen in, no clip that"
    " leaves less than 24 px of it, no slide or change of a size that went as far in that"
    " frame as it shows.  Not counted: what the user's own input draws (the text they type"
    " and its caret: all that is in the focused text field; the pressed state of the"
    " control under the pointer: all that is in it while the pointer is down and for 300 ms"
    " after; what a drag brings in: no more than the pointer has gone since it went down),"
    " what came or left inside an element that did (the outermost counts), what came where"
    " another left in the same frame, or left where another came, unless it shows 24 px or"
    " more beyond that other (an element drawn anew in place is no pop), what an opaque"
    " element drawn over it hides, the frames of a view transition and of the window"
    " crossing the width at which the page changes its layout.  Not seen: a box that grows"
    " from nothing or comes into view by a scroll (it is drawn all along), and what a clip,"
    " a mask or its colours hide.  What only a rule of the stylesheet shows (a hover) is"
    " found some frames late"
)

# Columns of the main table: metric, heading, format.
COLUMNS = (
    ("cls", "CLS", "{:.4f}"),
    ("shifts", "shifts", "{:.0f}"),
    ("jump_frames", "jumps", "{:.0f}"),
    ("jump_max_px", "max px", "{:.0f}"),
    ("pops", "pops", "{:.0f}"),
    ("line_frames", "line", "{:.0f}"),
    ("reversals", "back", "{:.0f}"),
    ("residue", "resid", "{:.0f}"),
    ("frame_p50", "p50", "{:.1f}"),
    ("frame_p95", "p95", "{:.1f}"),
    ("frame_p99", "p99", "{:.1f}"),
    ("frame_max", "max", "{:.0f}"),
    ("late_20", ">20", "{:.0f}"),
    ("late_50", ">50", "{:.0f}"),
    ("long_frames", "LoAF", "{:.0f}"),
    ("blocked_ms", "block", "{:.0f}"),
    ("layouts", "layout", "{:.0f}"),
    ("style_recalcs", "style", "{:.0f}"),
    ("layout_ms", "lay ms", "{:.0f}"),
    ("style_ms", "sty ms", "{:.0f}"),
    ("script_ms", "scr ms", "{:.0f}"),
    ("load_pct", "load%", "{:.0f}"),
)
IDLE_COLUMNS = (
    ("idle_frames", "frames", "{:.0f}"),
    ("idle_main_frames", "main frames", "{:.0f}"),
    ("idle_layouts", "layouts", "{:.0f}"),
    ("idle_style_recalcs", "style recalcs", "{:.0f}"),
    ("idle_script_ms", "script ms", "{:.1f}"),
)

# The smallest change of a metric that ``compare`` marks, whatever the
# spread of the repetitions: two runs of one tree differ by as much (the
# frame clock rounds, a frame is late, an event lands on the other side
# of a frame, a finger's scroll comes to rest 2px from where it did, a
# frame of 50 ms is a long animation frame in one run and not in the
# next: two quiet runs of S6, ten minutes apart, had 9 and 5 late frames
# and 6 and 2 long animation frames).
FLOOR = {
    "cls": 0.005, "shifts": 2, "jump_max_px": 3.0,
    "frame_p50": 1.0, "frame_p95": 1.0, "frame_p99": 17.0, "frame_max": 17.0,
    "late_20": 4, "late_50": 1, "long_frames": 4, "blocked_ms": 50.0,
    "layouts": 3, "style_recalcs": 5, "layout_ms": 5.0, "style_ms": 5.0,
}
# A change is marked only beyond this share of the larger of the two
# values.  A time follows the machine's load (four runs of one tree: the
# same script, style and layout work took up to 1.8 times as long), and
# the counts of layout and style passes follow the number of frames that
# were drawn (up to 7% apart while a stream ran on the phone).
SHARE = {
    "script_ms": 0.6, "style_ms": 0.5, "layout_ms": 0.5,
    "layouts": 0.08, "style_recalcs": 0.08,
}
# A machine is busy when its load average is above this percentage of
# its cores.  Measured on 80 cores, the same tree: switching chats (S6)
# had 4 long frames at a load of 7% and 10 at 18%, 6 late frames at 6%
# and 11 at 20%; a stream had 9 late frames at 13% and 27 at 32%.
BUSY_PCT = 15
# The metrics that follow the machine's load.  ``compare`` does not mark
# their change in a row one of whose two runs was measured on a busy
# machine.
PACED = frozenset((
    "frame_p50", "frame_p95", "frame_p99", "frame_max", "late_20", "late_50",
    "long_frames", "blocked_ms", "layouts", "style_recalcs",
    "layout_ms", "style_ms", "script_ms",
))


def percentile(values: list[float], share: float) -> float:
    """Return the nearest-rank percentile *share* (0..1) of *values*, 0.0 when empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def summarize(
    raw: dict[str, Any], work: dict[str, float], residue: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Return the metrics of one run.

    Args:
        raw: What ``__smooth.stop()`` returned.
        work: Main-thread work during the run (``Session.work``).
        residue: Anchors that did not return to their box, or None for a
            scenario that is not a round trip.

    Returns:
        The numbers under ``"numbers"``, the worst records under
        ``"shifts"``, ``"jumps"``, ``"lines"`` and ``"residue"``, the
        largest pops under ``"pops"``, the tally of every anchor's
        moves under ``"anchors"`` and the phases that had jumps, with
        their count of frames, under ``"phases"``.
    """
    intervals: list[float] = raw["intervals"]
    plain = [shift for shift in raw["shifts"] if not shift["input"]]
    after_input = [shift for shift in raw["shifts"] if shift["input"]]
    jumps = raw["moves"]
    numbers: dict[str, float] = {
        "cls": round(sum(shift["value"] for shift in plain), 5),
        "shifts": len(plain),
        "cls_after_input": round(sum(shift["value"] for shift in after_input), 5),
        "jump_frames": raw["move_frames"],
        "jumps": sum(tally["unexpected"] for tally in raw["anchors"].values()),
        "jump_max_px": max((tally["max_px"] for tally in raw["anchors"].values()), default=0.0),
        "pops": raw["pop_count"],
        "line_frames": raw["line_frames"],
        "gap_frames": raw["follow"]["gap_frames"],
        "gap_max_px": raw["follow"]["gap_max"],
        "reversals": raw["follow"]["reversals"],
        "frames": len(intervals),
        "frame_p50": percentile(intervals, 0.50),
        "frame_p95": percentile(intervals, 0.95),
        "frame_p99": percentile(intervals, 0.99),
        "frame_max": max(intervals, default=0.0),
        "late_20": sum(1 for interval in intervals if interval > 20),
        "late_50": sum(1 for interval in intervals if interval > 50),
        "long_frames": len(raw["long_frames"]),
        "blocked_ms": round(sum(frame["blocking_ms"] for frame in raw["long_frames"]), 1),
        "long_tasks": len(raw["long_tasks"]),
        "task_blocked_ms": round(sum(task["ms"] - 50 for task in raw["long_tasks"]), 1),
        "seconds": round(raw["duration_ms"] / 1000, 2),
        "probe_ms": raw["probe_ms"],
        "probe_max_ms": raw["probe_max_ms"],
    }
    numbers.update(work)
    numbers["script_ms"] = round(work["script_ms"] - raw["probe_ms"], 1)
    if residue is not None:
        numbers["residue"] = len(residue)
    return {
        "numbers": numbers,
        "shifts": sorted(plain, key=lambda shift: -shift["value"])[:WORST],
        "jumps": sorted(jumps, key=lambda jump: -jump["px"])[:WORST],
        "pops": sorted(raw["pops"], key=lambda pop: -pop["w"] * pop["h"])[:LARGEST],
        "anchors": raw["anchors"],
        "phases": {
            phase["name"]: phase["jump_frames"] for phase in raw["phases"] if phase["jump_frames"]
        },
        "lines": raw["lines"][:WORST],
        "residue": residue or [],
    }


def combine(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce the repetitions of one scenario to their median and spread.

    Returns:
        ``median`` and ``spread`` (largest minus smallest value: the
        noise floor of the scenario) per metric, and under ``worst`` the
        records of the repetition whose jump count is the median one.
    """
    keys = [key for key in runs[0]["numbers"] if all(key in run["numbers"] for run in runs)]
    median = {key: statistics.median_low([run["numbers"][key] for run in runs]) for key in keys}
    spread = {
        key: round(
            max(run["numbers"][key] for run in runs) - min(run["numbers"][key] for run in runs), 5
        )
        for key in keys
    }
    typical = next(
        run for run in runs if run["numbers"]["jump_frames"] == median["jump_frames"]
    )
    kept = ("shifts", "jumps", "pops", "anchors", "phases", "lines", "residue")
    return {"median": median, "spread": spread, "worst": {key: typical[key] for key in kept}}


def _cells(numbers: dict[str, float], columns: tuple[tuple[str, str, str], ...]) -> list[str]:
    """Format the *columns* of one table row; a metric the run lacks is a dash."""
    return [fmt.format(numbers[key]) if key in numbers else "-" for key, _, fmt in columns]


def _grid(rows: list[list[str]]) -> str:
    """Return *rows* as text columns, the first two left-aligned, the rest right-aligned."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = []
    for row in rows:
        cells = [
            cell.ljust(width) if i < 2 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths))
        ]
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


def _label(result: dict[str, Any]) -> list[str]:
    """Return the first two cells of the table row of *result*."""
    return [f"{result['scenario']} {result['title']}", result["profile"]]


def _failed(results: list[dict[str, Any]], where: str = "") -> str:
    """Return one line per scenario that could not run, or nothing.

    *where* says which of two compared result files the lines are about.
    """
    return "".join(
        f"\nFAILED{where} {result['scenario']} {result['profile']}: {result['error']}"
        for result in results
        if "error" in result
    )


def _page_errors(results: list[dict[str, Any]], where: str = "") -> str:
    """Return one line per scenario whose page threw an uncaught error, or nothing.

    *where* says which of two compared result files the lines are about.
    """
    lines = []
    for result in results:
        errors = [error for run in result.get("runs", []) for error in run.get("page_errors", [])]
        if errors:
            lines.append(
                f"\nPAGE ERRORS{where} {result['scenario']} {result['profile']}:"
                f" {len(errors)} in its repetitions, the first: {errors[0]}"
            )
    return "".join(lines)


def table(results: list[dict[str, Any]]) -> str:
    """Return the numbers of every scenario and profile as text tables.

    The first has the median of the shift, jump and frame metrics of
    every scenario; the second the spread of its repetitions (largest
    minus smallest value), the noise floor under which a change means
    nothing; the third the idle metrics of the scenarios that end with
    an idle measurement.  Scenarios that could not run follow, and
    those whose page threw an uncaught error.
    """
    head = [heading for _, heading, _ in COLUMNS]
    rows = [["median of the repetitions", "profile"] + head]
    spread = [["spread of the repetitions", "profile"] + head]
    idle = [["idle 3 s after", "profile"] + [heading for _, heading, _ in IDLE_COLUMNS]]
    for result in results:
        if "error" in result:
            continue
        rows.append(_label(result) + _cells(result["median"], COLUMNS))
        spread.append(_label(result) + _cells(result["spread"], COLUMNS))
        if "idle_frames" in result["median"]:
            idle.append(_label(result) + _cells(result["median"], IDLE_COLUMNS))
    grids = [_grid(rows), _grid(spread)] + ([_grid(idle)] if len(idle) > 1 else [])
    return "\n\n".join(grids) + _failed(results) + _page_errors(results)


def offenders(results: list[dict[str, Any]], limit: int = 10) -> str:
    """Return the worst layout shifts and jumps of a result file, with their elements.

    The pops follow: per scenario and profile that has some, their
    number and the largest ones (``LARGEST``), and what a pop is
    (``POPS_RULE``).
    """
    shifts = []
    jumps = []
    pops = []
    for result in results:
        if "error" in result:
            continue
        where = f"{result['scenario']} {result['profile']}"
        for shift in result["worst"]["shifts"]:
            moved = "; ".join(
                f"{source['element']} {source['from']} -> {source['to']}"
                for source in shift["sources"]
            )
            shifts.append((shift["value"], f"{where} [{shift['phase']}] {moved or '(no source)'}"))
        for jump in result["worst"]["jumps"]:
            jumps.append(
                (
                    jump["px"],
                    f"{where} [{jump['phase']}] {jump['anchor']} = {jump['element']}"
                    f" (left {jump['dl']:+g}, top {jump['dt']:+g},"
                    f" right {jump['dr']:+g}, bottom {jump['db']:+g})"
                    + (", while an animation ran on it" if jump.get("animation") else ""),
                )
            )
        largest = result["worst"].get("pops", [])
        if largest or result["median"].get("pops"):
            pops.append(f"  {where}: {result['median'].get('pops', 0):.0f}")
        pops += [
            f"    {pop['w']:g}x{pop['h']:g}  {pop['kind']} at {pop['t']:.0f} ms"
            f" [{pop['phase']}] {pop['element']}"
            for pop in largest
        ]
    lines = ["worst layout shifts (value, scenario, phase, element, box before -> after):"]
    lines += [f"  {value:.4f}  {text}" for value, text in sorted(shifts, reverse=True)[:limit]]
    lines.append("worst jumps (px, scenario, phase, anchor, edges moved):")
    lines += [f"  {px:6.1f}  {text}" for px, text in sorted(jumps, reverse=True)[:limit]]
    lines.append(
        f"pops (scenario: median number; the largest {LARGEST} of a repetition:"
        " size, appeared or left, time, phase, element):"
    )
    lines += pops
    lines.append(f"a pop is {POPS_RULE}.")
    return "\n".join(lines)


def compare(before: dict[str, Any], after: dict[str, Any]) -> str:
    """Return the change of every metric of the main table between two result files.

    A change is marked with ``*`` when it is larger than the noise floor
    of the scenario (the larger spread of the two files' repetitions)
    and than what two runs of one tree differ by (``FLOOR``,
    ``SHARE``).  The load column has the load of both runs; ``!``
    marks a row one of whose runs was measured on a busy machine
    (``BUSY_PCT``), and no metric of ``PACED`` is marked in such a row.
    Scenarios that only one file has, or that could not run in one of
    them, are left out of the table; the failed ones follow it, and
    those whose page threw an uncaught error.  Files
    measured with different versions of the harness (``harness`` of a
    result file) or on processors slowed differently (``slowdown``)
    get a first line that says so: their difference is not a change
    of the page alone.
    """
    versions = [before.get("harness", "unknown"), after.get("harness", "unknown")]
    speeds = [before.get("slowdown", 1), after.get("slowdown", 1)]
    warning = ""
    if versions[0] != versions[1]:
        warning = (
            f"NOT COMPARABLE: measured with different versions of the harness ({versions[0]}"
            f" before, {versions[1]} after); measure both trees with one version\n"
        )
    elif speeds[0] != speeds[1]:
        warning = (
            f"NOT COMPARABLE: measured on processors slowed {speeds[0]:g} times (before) and"
            f" {speeds[1]:g} times (after); measure both trees with one --slowdown\n"
        )
    old = {(r["scenario"], r["profile"]): r for r in before["results"]}
    rows = [["scenario", "profile"] + [heading for _, heading, _ in COLUMNS]]
    for result in after["results"]:
        base = old.get((result["scenario"], result["profile"]))
        if base is None or "error" in base or "error" in result:
            continue
        loads = [base["median"].get("load_pct", 0), result["median"].get("load_pct", 0)]
        busy = max(loads) > BUSY_PCT
        cells = []
        for key, _, fmt in COLUMNS:
            if key not in base["median"] or key not in result["median"]:
                cells.append("-")
                continue
            if key == "load_pct":
                cells.append(f"{loads[0]:.0f}>{loads[1]:.0f}" + ("!" if busy else ""))
                continue
            before_value, after_value = base["median"][key], result["median"][key]
            delta = after_value - before_value
            noise = max(
                base["spread"][key],
                result["spread"][key],
                FLOOR.get(key, 0),
                SHARE.get(key, 0) * max(before_value, after_value),
            )
            mark = "*" if abs(delta) > noise and not (busy and key in PACED) else ""
            cells.append(("+" if delta > 0 else "") + fmt.format(delta) + mark)
        rows.append(_label(result) + cells)
    return (
        warning
        + f"change from {before['tree']} to {after['tree']}"
        " (after minus before; * = more than the spread of the repetitions"
        " and than two runs of one tree differ by; load% = before>after,"
        f" ! = above {BUSY_PCT}% of the cores in one of the runs: frame pacing,"
        " times and layout and style counts are not marked there)\n"
        + _grid(rows)
        + _failed(before["results"], " before")
        + _failed(after["results"], " after")
        + _page_errors(before["results"], " before")
        + _page_errors(after["results"], " after")
    )
