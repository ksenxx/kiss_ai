# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests of how an estimate of the time left ages while its task keeps running.

The Task Progress panel does the same arithmetic in ``agedEta`` of
``media/main.js``; ``taskProgressEta.test.js`` states the times below
as the panel words them.
"""

from __future__ import annotations

import math

from kiss.agents.sorcar.eta_aging import aged, fresh_for
from kiss.agents.sorcar.time_left import TimeLeft


def seconds(estimate: TimeLeft) -> tuple[int, ...]:
    """Return *estimate* in whole seconds."""
    return tuple(round(value) for value in estimate)


def test_an_estimate_ages_into_the_finishes_that_are_still_possible() -> None:
    fresh = TimeLeft(300.0, 600.0, 1200.0)
    # Nothing has aged at the instant an estimate was asked for, or before it.
    assert aged(fresh, 0.0) is fresh and aged(fresh, -5.0) is fresh
    # A minute on, next to no finish is ruled out: a minute less is left.
    assert seconds(aged(fresh, 60.0)) == (240, 540, 1140)
    # At the likely time the task still runs: the time left has stopped falling ...
    assert seconds(aged(fresh, 600.0)) == (42, 264, 861)
    # ... and long past the range, the task has the more left the longer it has run:
    # in proportion to its age once the curve is followed no further.
    assert seconds(aged(fresh, 7200.0)) == (86, 577, 2029)
    day, week = aged(fresh, 86400.0), aged(fresh, 7 * 86400.0)
    assert seconds(day) == (608, 4060, 14062)
    assert all(math.isclose(late, 7 * early) for late, early in zip(week, day))
    # An estimate without a range has a small spread of its own.
    point = TimeLeft(600.0, 600.0, 600.0)
    assert seconds(aged(point, 540.0)) == (18, 71, 148)
    assert seconds(aged(point, 660.0)) == (5, 28, 82)
    # A lopsided range ages by the side the present is on: little is ruled out below the
    # likely time of a range that starts far under it, nearly all right above it.
    lopsided = TimeLeft(60.0, 3600.0, 4000.0)
    assert seconds(aged(lopsided, 1800.0)) == (1093, 2002, 2411)
    assert seconds(aged(lopsided, 3900.0)) == (30, 179, 510)


def test_an_estimate_stays_fresh_for_as_long_as_its_task_had_run() -> None:
    # Two minutes at least: the estimate asked for as its task starts is the weakest.
    assert [fresh_for(age) for age in (0.0, 15.0, 120.0)] == [120.0, 120.0, 120.0]
    # Then for the task's age, so the next one is asked for when the task is twice as old ...
    assert [fresh_for(age) for age in (121.0, 300.0, 1799.5)] == [121.0, 300.0, 1799.5]
    # ... and never for more than half an hour.
    assert [fresh_for(age) for age in (1800.0, 7200.0, 30 * 86400.0)] == [1800.0] * 3
    # A task asked about 15 s into it, each answer taking five seconds: its estimates until
    # the first one past its first hour, in seconds into it.
    asked = [15.0]
    while asked[-1] < 3600.0:
        asked.append(asked[-1] + 5.0 + fresh_for(asked[-1]))
    assert asked == [15.0, 140.0, 285.0, 575.0, 1155.0, 2315.0, 4120.0]


def test_an_aged_estimate_is_a_range_of_time_ahead_whatever_it_is_made_of() -> None:
    # Times under a second, ends on the wrong side of the likely time and ages from a
    # thousandth of the estimate to a billion seconds: what is left is ahead, and in order.
    estimates = [
        TimeLeft(0.2, 0.5, 30.0), TimeLeft(900.0, 600.0, 300.0), TimeLeft(0.0, 0.0, 0.0),
        TimeLeft(1.0, 1e6, 1e9), TimeLeft(300.0, 600.0, 1200.0),
    ]
    for estimate in estimates:
        for age in (1e-3, 0.5, 10.0, 450.0, 3600.0, 1e6, 1e9):
            low, best, high = aged(estimate, age)
            assert 0.0 < low < best < high < math.inf, (estimate, age)
