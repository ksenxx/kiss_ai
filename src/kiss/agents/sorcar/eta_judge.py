# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The judge of the finish-time predictor: how far off its estimates are.

The script of the ``/eta`` SEA (:mod:`kiss.agents.seas.eta.eta_sea`)
may be rewritten whole: its prompts, what its tool shows, its
correction.  What a change of it may not touch is the measure of
better, so it lives here, outside the script::

    uv run python -m kiss.agents.sorcar.eta_judge scorecard
    uv run python -m kiss.agents.sorcar.eta_judge backtest --sea <script> --split dev
    uv run python -m kiss.agents.sorcar.eta_judge replay --sea <script> --split dev --n 40

Each prints one JSON document.

``scorecard`` reports how the estimates of the last days turned out, as
they were shown and as the answering agent made them, in all and by
how far the task was, the size of the estimate, the answering model
and the day.

``backtest`` measures the script's ``calibrate`` method on the scored
estimates of the task history (:mod:`kiss.agents.sorcar.eta_observations`)
the way it is used: each estimate, oldest first, is corrected by a
fresh load of the script with the estimates whose outcomes were known
when it was made, and the result, as the time-left sentence states
it, is scored against the real finish.  It calls no model, costs
nothing and gives the same numbers every time on the same history
(which grows as tasks finish).

``replay`` measures the script's prompts and its ``task_context`` tool:
it asks the script's agent again at moments of finished tasks, one
moment per task, the context rebuilt as it stood, and scores the
answers next to the ones the agent gave at those moments when the
tasks ran.  A replay is a real model run per moment (about $0.50 on a
large model, never more than :data:`REPLAY_BUDGET_USD`, whatever
budget the script sets itself) and leaves no row in the task
history.  The same moments are asked at every call, so two scripts
are compared moment by moment: ``--out`` keeps a replay's answers,
``--against`` compares with a kept one.  An agent's answers vary from
run to run, so a difference counts only when it is well beyond its
standard error and the script lost no answers.

Every task is on one side of a fixed split, by its id: ``dev`` (four
in five) to try ideas on, ``heldout`` to check the one that won.  An
estimate is scored on its own side; the history it is corrected with
is every task that had finished, as it is when the SEA runs.

The metrics, in the order they count (:func:`measure`); a time under
one second counts as one second in all of them:

``mean_log_error``  the mean of ``|ln(most likely / real)|``: 0 is exact
``range_score``     the interval score of the range in ln units (its
                    width plus ten times what the real finish lies
                    outside it): lower is better, and a range cannot
                    win by being narrow and wrong or right and useless
``error``           the factor the most likely value is off by (median)
``within_2x``       the share of estimates within a factor of two
``coverage``        the share of real finishes inside the range; the
                    range is meant to hold :data:`TARGET_COVERAGE`
``width``           the range's high end over its low end (median)
``bias``            the factor the most likely value is too high by
                    (median); under 1 it is too low
``spread``          the mean of ``|ln(most likely / real)|`` once the
                    bias is taken out: what a correction cannot remove,
                    so the measure of the agent's own estimates

Those score an estimate at the instant it is made.  A user reads the
time left on the Task Progress panel at any minute of the run, from an
estimate that may be half an hour old by then, so ``backtest`` and
``scorecard`` also report what the panel showed (:func:`panel`):

``panel_error``     the mean of ``|ln(shown / real)|`` of the time left
                    over the minutes of a task, averaged over the tasks
``minute_error``    the same mean over all minutes: a long task counts
                    for more
``off_10x``         the share of minutes the panel was off by more than
                    a factor of ten
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
import sys
import threading
import time
from bisect import bisect_right
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from operator import itemgetter
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import eta_aging, eta_observations, time_left
from kiss.agents.sorcar.time_left import TimeLeft
from kiss.core import stop_signal
from kiss.core.utils import atomic_write_bytes, read_text_waiting_for_writer

TARGET_COVERAGE = 0.80
"""The share of real finishes the SEA's range is meant to hold."""

MIN_HISTORY = 100
"""An estimate is scored in a backtest once this many scored estimates precede it."""

HELDOUT_ONE_IN = 5
"""One task in this many is held out (:func:`in_split`)."""

REPLAY_BUDGET_USD = 1.0
"""The USD cap of one replayed run (the panel's cap of an update)."""

PANEL_PACE = 28 / 30
"""The panel's pace: the share of the time an estimate stayed fresh that the next one waits.

The panel asks for the next estimate once the one it has is no longer
fresh (:func:`~kiss.agents.sorcar.eta_aging.fresh_for`), which is at
least that long after it was asked for.  :func:`panel` leaves out the
ones that follow the one it kept more closely, with this much slack:
they are refreshes a user asked for, or the history of an earlier,
faster policy.
"""

SPLITS = ("dev", "heldout", "all")

BRIEF = ("n", "bias", "mean_log_error", "coverage")
"""The metrics the scorecard gives for a group of estimates."""


def script(sea: str) -> Path:
    """Return the SEA script to judge: the one at the path *sea*, else the installed one."""
    return Path(sea).resolve() if sea else eta_observations.PREDICTOR_SCRIPT


def load(sea: str) -> Any:
    """Return the SEA of :func:`script`, loaded.

    Raises:
        SeaError: When the script is broken (:func:`~kiss.agents.sorcar.sea_commands.load_sea`).
    """
    from kiss.agents.sorcar.sea_commands import load_sea

    return load_sea(script(sea))


def _digest(text: str) -> str:
    """Return the SHA-1 of *text* in hex: an order and a split of ids that never change."""
    return hashlib.sha1(text.encode()).hexdigest()


def in_split(task_id: str, split: str) -> bool:
    """Return whether task *task_id* is on the side *split* (``dev``, ``heldout`` or ``all``).

    The side is a property of the id alone, so it never changes as
    the history grows.
    """
    held = int(_digest(task_id), 16) % HELDOUT_ONE_IN == 0
    return split == "all" or held == (split == "heldout")


def _exact(scored: list[tuple[TimeLeft, float]]) -> dict[str, float]:
    """Return the metrics of :func:`measure`, not rounded."""
    if not scored:
        return {"n": 0}
    share = (1.0 - TARGET_COVERAGE) / 2.0
    over, score, inside, width, close = [], [], [], [], []
    for estimate, actual in scored:
        low_s, best_s, high_s = (max(seconds, 1.0) for seconds in estimate)
        real_s = max(actual, 1.0)
        low, high, real = math.log(low_s), math.log(high_s), math.log(real_s)
        over.append(math.log(best_s) - real)
        score.append(high - low + (max(low - real, 0.0) + max(real - high, 0.0)) / share)
        inside.append(low_s <= real_s <= high_s)
        width.append(high - low)
        close.append(best_s <= 2.0 * real_s and real_s <= 2.0 * best_s)
    off = [abs(one) for one in over]
    bias = statistics.median(over)
    return {
        "n": len(scored),
        "mean_log_error": statistics.fmean(off),
        "range_score": statistics.fmean(score),
        "error": math.exp(statistics.median(off)),
        "within_2x": statistics.fmean(close),
        "coverage": statistics.fmean(inside),
        "width": math.exp(statistics.median(width)),
        "bias": math.exp(bias),
        "spread": statistics.fmean(abs(one - bias) for one in over),
    }


def _rounded(metrics: dict[str, float]) -> dict[str, float]:
    """Return *metrics* (:func:`_exact`) as a report gives them: three decimals, ``width`` two."""
    return {key: round(value, 2 if key == "width" else 3) for key, value in metrics.items()}


def measure(scored: list[tuple[TimeLeft, float]]) -> dict[str, float]:
    """Return the metrics of estimates against the real time left (see the module docstring).

    Args:
        scored: Each estimate with the seconds its task really had left.
    """
    return _rounded(_exact(scored))


def _agent(one: dict[str, Any]) -> TimeLeft:
    """Return the answering agent's own estimate of observation *one*."""
    return TimeLeft(one["low_s"], one["best_s"], one["high_s"])


def _shown(one: dict[str, Any]) -> TimeLeft:
    """Return the estimate the user was shown for observation *one*."""
    return TimeLeft(one["shown_low_s"], one["shown_best_s"], one["shown_high_s"])


def _eligible(
    scored: list[dict[str, Any]], split: str,
) -> Iterator[tuple[dict[str, Any], int]]:
    """Yield each estimate of *scored* on the side *split*, oldest first, with its history's size.

    *scored* is every scored estimate in the order the outcomes were
    known (:func:`~kiss.agents.sorcar.eta_observations.history`), so
    the history known when an estimate was made
    (:func:`~kiss.agents.sorcar.eta_observations.known_at`) is that
    many of the first ones, whatever their side.  An estimate preceded
    by fewer than :data:`MIN_HISTORY` of those is left out: until then
    the SEA's prior leads the correction, and the prior is constants
    read off the dev side of this very history.
    """
    known = [eta_observations.known_at(one) for one in scored]
    for one in sorted(scored, key=itemgetter("asked_at")):
        count = bisect_right(known, one["asked_at"])
        if count >= MIN_HISTORY and in_split(one["task_id"], split):
            yield one, count


def backtest(sea: str, made: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Return every scored estimate of *split* with what the script *sea* would have shown for it.

    Each estimate (:func:`_eligible`) is handed to the ``calibrate``
    method of the script, loaded anew as the task-info panel loads it
    for every estimate (nothing a script keeps from one call helps it
    in the next), as it was known when it was made (the keys of
    :data:`~kiss.agents.sorcar.eta_observations.QUERY_KEYS`, never its
    outcome) together with the history known then, in copies: a row a
    script changes (seconds made minutes in place) is changed for no
    later estimate, no other split and no other script.  The result counts
    as the time-left sentence states it
    (:func:`~kiss.agents.sorcar.time_left.stated`); one that is no
    estimate (:func:`~kiss.agents.sorcar.time_left.is_estimate`)
    counts as the agent's own, which is what the SEA shows then.

    Args:
        sea: The path of the SEA script; ``""`` is the installed one (:func:`script`).
        made: The estimates of the history (``eta_observations.predictions``).
        split: ``dev``, ``heldout`` or ``all``.

    Returns:
        The observations scored, each with ``estimate``, the
        :class:`~kiss.agents.sorcar.time_left.TimeLeft` shown.

    Raises:
        Exception: What the script raises, as its user would get it
            (``AttributeError`` for a result that is no ``TimeLeft``).
    """
    items = []
    scored = eta_observations.history(made, math.inf)
    for one, count in _eligible(scored, split):
        query = {key: one[key] for key in eta_observations.QUERY_KEYS}
        past = [row.copy() for row in itertools.islice(scored, count)]
        estimate = load(sea).calibrate(query, past)
        if not time_left.is_estimate(estimate):
            estimate = _agent(one)
        items.append(one | {"estimate": time_left.stated(estimate)})
    return items


def _minutes_off(paced: list[dict[str, Any]]) -> list[float]:
    """Return ``|ln(shown / real)|`` of the time left at every minute the panel showed *paced*.

    *paced* is the estimates of one task that were answered while it
    ran, oldest first.  From the first answer to the task's end the
    panel shows the latest answer, aged by the time the task has run
    since it was asked for (:func:`~kiss.agents.sorcar.eta_aging.aged`).
    Under a minute the panel says "less than a minute", so a shown and
    a real time left count as a minute at least.
    """
    ended = paced[0]["asked_at"] + paced[0]["actual_s"]
    off, at, index = [], paced[0]["answered_at"], 0
    while at < ended:
        while index + 1 < len(paced) and paced[index + 1]["answered_at"] <= at:
            index += 1
        one = paced[index]
        left = eta_aging.aged(one["estimate"], at - one["asked_at"]).best
        off.append(abs(math.log(max(left, 60.0) / max(ended - at, 60.0))))
        at += 60.0
    return off


def panel(items: list[dict[str, Any]]) -> dict[str, float]:
    """Return how far off the time left on the Task Progress panel was (see the module docstring).

    Args:
        items: Scored estimates, each with the ``estimate`` shown for
            it (a :func:`backtest`'s items).  The ones answered after
            their task ended were never shown, and the ones that follow
            a kept one of their task before it stopped being fresh
            (:data:`PANEL_PACE`) are left out.

    Returns:
        The number of ``tasks`` and ``minutes`` the panel showed an
        estimate for and the three metrics; ``{"tasks": 0}`` when it
        showed none.
    """
    by_task: dict[str, list[dict[str, Any]]] = {}
    for one in sorted(items, key=itemgetter("asked_at")):
        if one["answered_at"] < one["asked_at"] + one["actual_s"]:
            paced = by_task.setdefault(one["task_id"], [])
            if not paced or one["asked_at"] - paced[-1]["asked_at"] >= PANEL_PACE * (
                eta_aging.fresh_for(paced[-1]["elapsed_s"])
            ):
                paced.append(one)
    tasks = [_minutes_off(paced) for paced in by_task.values()]
    minutes = list(itertools.chain.from_iterable(tasks))
    if not minutes:
        return {"tasks": 0}
    return _rounded({
        "tasks": len(tasks),
        "minutes": len(minutes),
        "panel_error": statistics.fmean(statistics.fmean(task) for task in tasks),
        "minute_error": statistics.fmean(minutes),
        "off_10x": statistics.fmean(off > math.log(10.0) for off in minutes),
    })


def backtest_report(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the metrics of a :func:`backtest`.

    The agent's own estimates, the SEA's, and what the panel showed by the SEA's.
    """
    return {
        "tasks": len({one["task_id"] for one in items}),
        "agent": measure([(_agent(one), one["actual_s"]) for one in items]),
        "sea": measure(_shown_scored(items)),
        "panel": panel(items),
    }


def _shown_scored(items: list[dict[str, Any]]) -> list[tuple[TimeLeft, float]]:
    """Return each item of a :func:`backtest` as :func:`measure` takes it: shown, and real."""
    return [(one["estimate"], one["actual_s"]) for one in items]


def moments(made: list[dict[str, Any]], split: str, n: int) -> list[dict[str, Any]]:
    """Return *n* scored estimates of *split* to ask again: one per task, the same at every call.

    The tasks are taken in the order of a hash of their ids and the
    estimate of a task is the one whose own id hashes lowest, so the
    choice depends on nothing but the history, a larger *n* only adds
    moments, and every task is as likely to be asked about as another.
    """
    by_task: dict[str, dict[str, Any]] = {}
    for one, _count in _eligible(eta_observations.history(made, math.inf), split):
        kept = by_task.setdefault(one["task_id"], one)
        if _digest(one["id"]) < _digest(kept["id"]):
            by_task[one["task_id"]] = one
    return [by_task[task_id] for task_id in sorted(by_task, key=_digest)][:n]


def ask_again(sea: Path, model: str, one: dict[str, Any]) -> dict[str, Any]:
    """Ask the SEA script *sea* again at the moment the scored estimate *one* was made.

    A real run of the script (:func:`~kiss.agents.sorcar.headless.run_sea`):
    its prompt names the task and the instant of *one*, so the script
    shows its agent the task as it stood and corrects the answer with
    the history known then.  The run is capped at
    :data:`REPLAY_BUDGET_USD` as the panel caps an update, whatever
    ``max_budget`` the script sets; a ``model`` the script sets answers
    in the place of *model*, as it does in the panel.

    Args:
        sea: The SEA script (:func:`script`).
        model: The model to ask; ``""`` asks the one that answered then.
        one: The scored estimate (an observation).

    Returns:
        The moment (``id``, ``task_id``, ``asked_at``, ``actual_s``),
        the ``model`` the run asked, ``logged`` (the agent's own
        estimate made then), ``agent`` and ``sea`` (the agent's own
        estimate now and what the script made of it, each low, most
        likely and high in seconds; ``None`` when the run stated
        none), the run's ``cost`` (USD), ``seconds`` (how long the
        user waited for the answer), the ``answer`` text and its
        ``error`` (``""`` when it returned).
    """
    from kiss.agents.sorcar.chat_sorcar_agent import _extract_result_summary
    from kiss.agents.sorcar.headless import run_sea

    started = time.monotonic()
    outcome = run_sea(
        sea, eta_observations.target_text(one["task_id"], one["asked_at"]),
        model=model or one["model"], budget_cap=REPLAY_BUDGET_USD,
    )
    answer = _extract_result_summary(outcome.result)
    read = time_left.split(answer)
    return {
        "id": one["id"],
        "task_id": one["task_id"],
        "asked_at": one["asked_at"],
        "actual_s": one["actual_s"],
        "model": outcome.model,
        "logged": list(_agent(one)),
        "agent": list(read.agent or read.estimate) if read.estimate else None,
        "sea": list(read.estimate) if read.estimate else None,
        "cost": round(outcome.budget_used, 4),
        "seconds": round(time.monotonic() - started, 2),
        "answer": answer,
        "error": outcome.error,
    }


def _ask_on_worker(
    halt: threading.Event, sea: Path, model: str, one: dict[str, Any],
) -> dict[str, Any]:
    """Run :func:`ask_again` on a pool thread whose Stop is *halt*, the replay's.

    A run that raises sets *halt* before its thread can take a queued run.

    Raises:
        CancelledError: The replay was over when the pool got to this
            run, which calls nothing of the script then: the queued
            runs stay with the pool, which the replay waits for.
    """
    if halt.is_set():
        raise CancelledError
    stop_signal.set_thread_stop_event(halt)
    try:
        return ask_again(sea, model, one)
    except BaseException:
        halt.set()
        raise
    finally:
        stop_signal.set_thread_stop_event(None)


def replay(
    sea: Path, made: list[dict[str, Any]], split: str, n: int, model: str, jobs: int,
) -> list[dict[str, Any]]:
    """Ask the SEA script *sea* again at *n* moments of *split*, *jobs* runs at a time.

    A replay that ends early (Ctrl-C, a run that raised) is the Stop of
    the runs still going (:mod:`kiss.core.stop_signal`) and starts none
    of the queued ones: their answers would be dropped, and each is
    paid for.  A script whose own code never returns is not ended by
    it: a run is a thread of this process.

    Args:
        sea: The SEA script (:func:`script`).
        made: The estimates of the history (``eta_observations.predictions``).
        split: ``dev``, ``heldout`` or ``all``.
        n: How many moments (:func:`moments`).
        model: The model to ask; ``""`` asks each moment's own.
        jobs: How many runs at a time.

    Returns:
        One :func:`ask_again` result per moment, in the order of :func:`moments`.
    """
    picked = moments(made, split, n)
    halt = threading.Event()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        try:
            runs = [pool.submit(_ask_on_worker, halt, sea, model, one) for one in picked]
            # The first run that raises ends the wait; a run the pool got to after it
            # (its CancelledError) does not hide its error.
            for run in as_completed(runs):
                if not isinstance(run.exception(), CancelledError):
                    run.result()
            return [run.result() for run in runs]
        finally:
            halt.set()  # whatever ended the wait, no run goes on behind it


def _off(estimate: list[float], actual: float) -> float:
    """Return ``|ln(most likely / real)|`` of *estimate* (low, most likely, high; seconds)."""
    return abs(math.log(max(estimate[1], 1.0)) - math.log(max(actual, 1.0)))


def _change(
    before: list[dict[str, Any]], old: str, after: list[dict[str, Any]], new: str,
) -> dict[str, float]:
    """Return how far off the *new* estimates of *after* are, next to the *old* ones of *before*.

    Over the ``n`` moments (:func:`ask_again` results) that have both:
    the ``mean`` change of ``|ln(most likely / real)|`` (below 0 the
    new ones are closer) and its standard error ``stderr``.  ``lost``
    and ``gained`` count the moments of both that have only the old
    estimate and only the new one: a change that answers fewer
    moments has not been measured on the ones it dropped.
    """
    earlier = {one["id"]: one[old] for one in before}
    pairs = [
        (earlier[one["id"]], one[new], one["actual_s"])
        for one in after
        if one["id"] in earlier
    ]
    moved = [_off(now, real) - _off(then, real) for then, now, real in pairs if then and now]
    change: dict[str, float] = {
        "n": len(moved),
        "lost": sum(1 for then, now, _real in pairs if then and not now),
        "gained": sum(1 for then, now, _real in pairs if now and not then),
    }
    if len(moved) >= 2:
        change["mean"] = round(statistics.fmean(moved), 3)
        change["stderr"] = round(statistics.stdev(moved) / math.sqrt(len(moved)), 3)
    return change


def replay_report(items: list[dict[str, Any]], against: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the metrics of a :func:`replay`, next to the logged estimates and to another replay.

    Args:
        items: The replay's :func:`ask_again` results.
        against: Those of an earlier replay of the same moments (the
            script to beat), or an empty list.

    Returns:
        ``moments`` asked and ``answered`` with an estimate, the
        ``cost`` (USD), the median and the slowest tenth of the
        ``seconds`` a run took (``seconds_median``, ``seconds_p90``;
        absent in a replay kept before runs were timed), the
        metrics of the estimates ``logged`` at the answered moments
        when the tasks ran, of the ``agent``'s own estimates now and
        of what the ``sea`` made of them, and the paired changes
        (:func:`_change`): ``agent_vs_logged`` and, with
        *against*, ``agent_vs_against`` and ``sea_vs_against``.
    """
    answered = [one for one in items if one["sea"]]
    report: dict[str, Any] = {
        "moments": len(items),
        "answered": len(answered),
        "cost": round(sum(one["cost"] for one in items), 2),
    }
    seconds = sorted(one["seconds"] for one in items if "seconds" in one)
    if seconds:
        report["seconds_median"] = round(statistics.median(seconds), 2)
        report["seconds_p90"] = seconds[min(len(seconds) - 1, int(0.9 * len(seconds)))]
    for name in ("logged", "agent", "sea"):
        report[name] = measure([(TimeLeft(*one[name]), one["actual_s"]) for one in answered])
    report["agent_vs_logged"] = _change(items, "logged", items, "agent")
    if against:
        report["agent_vs_against"] = _change(against, "agent", items, "agent")
        report["sea_vs_against"] = _change(against, "sea", items, "sea")
    return report


def _stage(one: dict[str, Any]) -> str:
    """Return how far its task was when the estimate *one* was made (known in hindsight)."""
    done = one["elapsed_s"] / (one["elapsed_s"] + one["actual_s"])
    return ("0-33% of the run", "33-67% of the run", "67-100% of the run")[min(int(done * 3), 2)]


def _size(one: dict[str, Any]) -> str:
    """Return the size class of the agent's most likely time left in the estimate *one*."""
    minutes = one["best_s"] / 60.0
    return "00-10 min" if minutes < 10 else "10-60 min" if minutes < 60 else "60+ min"


def _model(one: dict[str, Any]) -> str:
    """Return the model that answered the estimate *one*."""
    return str(one["model"] or "unknown")


def _day(one: dict[str, Any]) -> str:
    """Return the UTC day the estimate *one* was asked for."""
    return time.strftime("%Y-%m-%d", time.gmtime(one["asked_at"]))


GROUPS: tuple[tuple[str, Callable[[dict[str, Any]], str]], ...] = (
    ("by_stage", _stage), ("by_size", _size), ("by_model", _model), ("by_day", _day),
)
"""The scorecard's groups: the report key and the label an estimate gets."""


def _card(scored: list[dict[str, Any]], keys: tuple[str, ...] = ()) -> dict[str, Any]:
    """Return the metrics of the estimates *scored* as ``shown`` and as the ``agent`` made them.

    Only the metrics *keys* when given.
    """
    card = {
        "shown": measure([(_shown(one), one["actual_s"]) for one in scored]),
        "agent": measure([(_agent(one), one["actual_s"]) for one in scored]),
    }
    if keys:
        card = {name: {key: metrics[key] for key in keys} for name, metrics in card.items()}
    return card


def scorecard(made: list[dict[str, Any]]) -> dict[str, Any]:
    """Return how the estimates *made* turned out (``eta_observations.predictions``).

    Returns:
        The number of ``estimates``, how many are ``scored`` (their
        task finished successfully) over how many ``tasks``, the metrics
        of the scored ones as ``shown`` to the user and as the
        answering ``agent`` made them, what the ``panel`` showed by the
        shown ones (:func:`panel`), and :data:`BRIEF` metrics of both
        for each group of :data:`GROUPS`.
    """
    scored = eta_observations.history(made, math.inf)
    report: dict[str, Any] = {
        "estimates": len(made),
        "scored": len(scored),
        "tasks": len({one["task_id"] for one in scored}),
    }
    report |= _card(scored)
    report["panel"] = panel([one | {"estimate": _shown(one)} for one in scored])
    for name, label in GROUPS:
        groups: dict[str, list[dict[str, Any]]] = {}
        for one in scored:
            groups.setdefault(label(one), []).append(one)
        report[name] = {key: _card(groups[key], BRIEF) for key in sorted(groups)}
    return report


def _count(text: str) -> int:
    """Return *text* as a whole number above 0 (the ``argparse`` type of ``--n`` and ``--jobs``)."""
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number above 0")
    return number


def main(argv: list[str] | None = None) -> int:
    """Run the judge's command line (see the module docstring) and print its JSON report.

    Args:
        argv: The arguments; ``None`` reads the process's.
    """
    parser = argparse.ArgumentParser(
        prog="eta_judge", description="Measure the finish-time predictor (the /eta SEA).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    card = commands.add_parser("scorecard", help="how the estimates of the last days turned out")
    card.add_argument("--days", type=float, default=7.0, help="how far back (default 7)")
    back = commands.add_parser("backtest", help="measure the script's calibrate() for free")
    again = commands.add_parser("replay", help="ask the script's agent again (paid model runs)")
    for command in (back, again):
        command.add_argument("--sea", default="", help="the SEA script (default: the installed)")
        command.add_argument("--split", choices=SPLITS, default="dev")
        command.add_argument("--days", type=float, default=eta_observations.HISTORY_DAYS)
    again.add_argument("--n", type=_count, default=20, help="moments to ask at (default 20)")
    again.add_argument("--model", default="", help="ask this model (default: each moment's own)")
    again.add_argument("--jobs", type=_count, default=4, help="runs at a time (default 4)")
    again.add_argument("--out", default="", help="keep the report and every answer in this file")
    again.add_argument("--against", default="", help="compare with the replay kept in this file")
    args = parser.parse_args(argv)
    made = eta_observations.predictions(args.days)
    if args.command == "scorecard":
        report = scorecard(made)
    elif args.command == "backtest":
        report = backtest_report(backtest(args.sea, made, args.split))
    else:
        # read, and put through the report, before any run is paid for: a kept replay that
        # is missing or broken fails here, while one that a replay is replacing is waited
        # for (on Windows its name cannot be opened, or is not there, for an instant)
        kept = []
        if args.against:
            kept = json.loads(read_text_waiting_for_writer(Path(args.against)))["items"]
        replay_report(kept, kept)
        items = replay(script(args.sea), made, args.split, args.n, args.model, args.jobs)
        report = replay_report(items, kept)
        if args.out:
            # replaced whole: a ``replay --against`` this file never reads it emptied or half
            # written, and a write that fails leaves the answers kept before
            kept_now = json.dumps(report | {"items": items}, indent=1)
            atomic_write_bytes(Path(args.out), kept_now.encode("utf-8"), create_mode=0o666)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
