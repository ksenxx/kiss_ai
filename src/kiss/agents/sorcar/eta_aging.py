# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""How an estimate of the time left ages while its task keeps running.

An estimate (:class:`~kiss.agents.sorcar.time_left.TimeLeft`: low, most
likely and high, in seconds from the instant it was asked for) is read
as a distribution of the task's finish: half of the finishes come
before the most likely time, a tenth before the low end and a tenth
after the high end, with a normal curve in the logarithm of the time on
each side of the most likely one.  Some time later the task still runs,
which rules out every finish before now; what is left of the
distribution says how long the task has from now on
(:func:`aged`: the median residual life of survival analysis).

The Task Progress panel shows that instead of counting the first
estimate down to zero (``agedEta`` in ``media/main.js`` is the same
arithmetic), and the judge scores what the panel shows by it
(:func:`kiss.agents.sorcar.eta_judge.panel`).

An aged estimate is still the old one: the next is asked for once it is
no longer fresh (:func:`fresh_for`), which comes soon for an estimate
made early in a task, when there was little to go by.
"""

from __future__ import annotations

import math
from statistics import NormalDist

from kiss.agents.sorcar.time_left import TimeLeft

_NORMAL = NormalDist()
# The ends of a range are its 10% and 90% points: this many spreads from the median.
_RANGE_SPREADS = _NORMAL.inv_cdf(0.9)
# A range end that equals the most likely time states no spread: this one
# (in ln units) stands in, so that the distribution has a tail to age into.
_MIN_SPREAD = 0.1
# Further out than this many spreads the normal curve is below what a float
# tells from zero: an older estimate ages on in proportion to its age.
_MAX_SPREADS = 8.0
# The shares of the finishes still possible that come before the low end,
# the most likely time and the high end of the aged estimate.
_SHARES = (0.1, 0.5, 0.9)

SHORTEST_FRESH_S = 2 * 60.0
"""The least an estimate stays fresh: the one asked for as its task starts."""

LONGEST_FRESH_S = 30 * 60.0
"""The most an estimate stays fresh, however long its task had run."""


def fresh_for(task_age_s: float) -> float:
    """Return the seconds an estimate asked for *task_age_s* into its task stays fresh.

    As long as the task had run by then, :data:`SHORTEST_FRESH_S` at
    least and :data:`LONGEST_FRESH_S` at most, counted from the end of
    the run that answered it.  So the next estimate is asked for when
    the task is a little more than twice as old: asked first as its
    task starts, an estimate is asked for again about two, five, ten,
    nineteen and thirty-nine minutes into the task and every half hour
    from then on.  Asked at fixed ages of 182 tasks (2026-12-21), an estimate is
    off by a factor of 2.9 on average 15 seconds into its task, 2.4 at
    two minutes and 2.1 at five, and six tasks in ten end within half an
    hour: with these early estimates the time left on the panel was 9%
    closer to the real one than with one estimate every half hour.

    Args:
        task_age_s: How long the task had run when the estimate was asked for.
    """
    return min(max(task_age_s, SHORTEST_FRESH_S), LONGEST_FRESH_S)


def aged(estimate: TimeLeft, age_s: float) -> TimeLeft:
    """Return the time left *age_s* seconds after *estimate* was asked for, its task still running.

    The low end, the most likely value and the high end are the 10%,
    50% and 90% points of the remaining time among the finishes that
    are still possible, in seconds from now.  Right after the estimate
    they are the estimate less its age; as the age nears the most
    likely time they stop falling, and past the range they grow with
    the age, as the time left of a task that has outrun its estimate
    does.  Two liberties are taken with that distribution: a side of
    the range narrower than a spread of a tenth (in ln units) is read
    as that wide, so that an estimate stated without a range still has
    a tail to age into, and an age further out than eight spreads is
    read as that far out, from where the time left grows in proportion
    to the age.  Once aged, none of the three is negative.

    Args:
        estimate: The estimate, in seconds from the instant it was asked for.
        age_s: The seconds since that instant; nothing has aged at 0 or less.
    """
    if age_s <= 0:
        return estimate
    best = max(estimate.best, 1.0)
    below = max(math.log(best / max(min(estimate.low, best), 1.0)) / _RANGE_SPREADS, _MIN_SPREAD)
    above = max(math.log(max(estimate.high, best) / best) / _RANGE_SPREADS, _MIN_SPREAD)
    now = math.log(age_s / best)
    now = min(now / (above if now > 0 else below), _MAX_SPREADS)
    # The age itself, unless it lies further out than the curve is followed.
    reached = math.exp(now * (above if now > 0 else below))
    possible = _NORMAL.cdf(-now)
    left = []
    for share in _SHARES:
        finish = -_NORMAL.inv_cdf(possible * (1.0 - share))
        finish = math.exp(finish * (above if finish > 0 else below))
        left.append(age_s * (finish / reached - 1.0))
    return TimeLeft(*left)
