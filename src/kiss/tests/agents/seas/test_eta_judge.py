# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the judge of the ``/eta`` finish-time predictor.

The corrected time-left sentence written and read back (``time_left``), the observations
joined from the predictor's rows and their tasks (``eta_observations``), the judge's metrics,
backtest, replay, scorecard and command line (``eta_judge``), and a task's context as it
stood at a past instant (``task_digest.context``).

A predictor row is persisted as ``run_task_update_sea`` persists its child: a side-channel
sub-agent of the task that runs ``eta_sea``, ended when its answer was there.  A replay is a
real ``headless.run_sea``: its script subclasses the installed SEA and names the scripted
local model server as its model's endpoint, so no paid model is asked and no product code is
replaced.  A charge that reaches a finished row is made by the functions the daemon makes it
with.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import math
import signal
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.eta import eta_sea
from kiss.agents.sorcar import (
    eta_judge,
    eta_observations,
    persistence,
    sorcar_agent,
    task_digest,
    time_left,
)
from kiss.agents.sorcar.eta_aging import aged
from kiss.agents.sorcar.sea_settings import SeaError
from kiss.agents.sorcar.time_left import Split, TimeLeft
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.seas.conftest import persist_task
from kiss.tests.agents.seas.sea_contract import tool_results
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    ScriptedHandler,
    finish_body,
    serve,
    tool_call_body,
)
from kiss.tests.server.pause import Pause

pytestmark = pytest.mark.usefixtures("empty_history")

PROMPT = "Fix the parser"
AGENT = TimeLeft(480.0, 720.0, 1200.0)
SHOWN = TimeLeft(540.0, 1140.0, 2460.0)
UNKNOWN = "<p>Waiting for the user. Time left: unknown.</p>"
# A script that checks what the judge hands it, then returns no estimate: low above high and,
# by turns, a high end beyond a year (the time-left sentence can state neither).
BROKEN_SEA = """\
from kiss.agents.seas.eta.eta_sea import EtaSea
from kiss.agents.sorcar.eta_judge import MIN_HISTORY
from kiss.agents.sorcar.eta_observations import QUERY_KEYS, known_at
from kiss.agents.sorcar.time_left import TimeLeft


class BrokenEta(EtaSea):
    def calibrate(self, known, past):
        assert set(known) == set(QUERY_KEYS) and len(past) >= MIN_HISTORY
        assert all(0 < known_at(one) <= known["asked_at"] for one in past)
        return (TimeLeft(9.0, 5.0, 1.0), TimeLeft(1.0, 2.0, 4e7))[known["update_index"] % 2]
"""
# A script whose correction is the expression ``{result}``; it counts the calls of its
# ``calibrate`` since it was loaded, in the module and on the instance.
SCRIPTED_SEA = """\
from kiss.agents.seas.eta.eta_sea import EtaSea
from kiss.agents.sorcar.time_left import TimeLeft

calls = 0


class ScriptedEta(EtaSea):
    calls = 0

    def calibrate(self, known, past):
        global calls
        calls += 1
        self.calls += 1
        return {result}
"""
# A result: the two counts, at 61 seconds each, under the size of the history in minutes.
COUNTED = "TimeLeft(61.0 * calls, 61.0 * self.calls, 60.0 * len(past))"
# A result: the real time left of the history's first row, once the script made the seconds
# of every row it was handed minutes, in place.
IN_MINUTES = (
    '[one.update(actual_s=one["actual_s"] / 60.0) for one in past]'
    ' and TimeLeft(60.0, 60.0 * past[0]["actual_s"], 6e4)'
)
# The installed SEA, its model asked at the scripted local server ``{url}``, with the
# settings ``{more}`` of its own.
LOCAL_SEA = """\
from kiss.agents.seas.eta.eta_sea import EtaSea


class LocalEta(EtaSea):
    def settings(self, settings):
        local = {{"base_url": {url!r}, "api_key": "local"}}
        return super().settings(settings) | {{"model_config": local}} | {more!r}
"""
# More of that class: each run of the script adds the question it asks, a line that names
# its target, to the file ``{log}``, then stays in its script until its replay is stopped
# (30 s at most), so the pool's thread takes no other run before that; the run whose target
# is ``{broken}`` (when not empty) raises in its script, once another run is in its own.
LOGGED_RUNS = """
    def prompt(self, task):
        import pathlib, time
        from kiss.core.stop_signal import get_thread_stop_event

        with open({log!r}, "a", encoding="utf-8") as log:
            log.write(task.replace("\\n", " ") + "\\n")
        if {broken!r} and {broken!r} in task:
            while len(pathlib.Path({log!r}).read_text().splitlines()) < 2:
                time.sleep(0.01)
            raise RuntimeError("broken prompt")
        get_thread_stop_event().wait(30)
        return super().prompt(task)
"""


def write_sea(folder: Path, source: str, name: str = "eta_test_sea") -> str:
    """Write the SEA script *source* into *folder* as ``<name>.py`` and return its path."""
    path = folder / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    return str(path)


def answer(agent: TimeLeft, shown: TimeLeft | None = None) -> str:
    """Return an answer that ends by stating *agent* in minutes, restated to *shown* when given."""
    low, best, high = (f"{seconds / 60.0:g}" for seconds in agent)
    text = f"<p>Half of the tests ran. Time left: {low}-{high} min, most likely {best} min.</p>"
    return time_left.restate(text, shown) if shown else text


def persist_estimate(
    task_id: str, asked_at: float, text: str, *, took: float = 1.0, named: str = "",
    legacy: bool = False, **columns: Any,
) -> str:
    """Persist a predictor row about *task_id*, a side-channel child of it; return the row's id.

    The SEA's row has the SEA's prompt, which names the task (*named* when given) and
    *asked_at*; a *legacy* row (the ``/ask`` agent's) names neither and was created at
    *asked_at*.  The row ended, its answer there, *took* seconds after *asked_at*.
    *columns* go to the row.
    """
    prompt = eta_sea.EtaSea().prompt(eta_observations.target_text(named or task_id, asked_at))
    ended = {"endTs": round((asked_at + took) * 1000)}
    columns = {"sea": eta_observations.PREDICTOR_SEA} | ended | columns
    if legacy:
        prompt = eta_observations.LEGACY_QUESTION + ", and what are its partial results?"
        columns |= {"sea": "", "timestamp": asked_at}
    side_channel = {"parent_task_id": task_id, "side_channel": True}
    return persist_task(prompt, (), text, success=True, subagent=side_channel, **columns)


def persist_run(
    start: float, end: float, *answers: tuple[float, str], success: bool = True, **columns: Any,
) -> str:
    """Persist a task that ran from *start* to *end* (epoch seconds; 0: it still runs).

    *answers* are the SEA's estimates of it: the instant each was asked at and its stored
    answer.  *columns* go to the task's row.  Returns the task's id.
    """
    task_id = persist_task(
        PROMPT, (), "<p>Done.</p>" if end else None, success=success,
        startTs=int(start * 1000), endTs=int(end * 1000), **columns,
    )
    for asked_at, text in answers:
        persist_estimate(task_id, asked_at, text)
    return task_id


def synthetic_history() -> list[str]:
    """Persist 30 or more finished 50-minute tasks, five estimates each; return their ids in order.

    One task an hour, so ``MIN_HISTORY`` scored estimates precede those of the 21st task on.
    The real time left is 2.5 times the agent's most likely value, over 0.8, 1 or 1.25 by
    turns, and the estimate shown doubles the agent's.  Task ids are random, so tasks are
    added until each side of the split holds one of the tasks a backtest scores.
    """
    first = float(int(time.time())) - 3 * 86400.0
    ids: list[str] = []
    while len(ids) < 30 or len({eta_judge.in_split(one, "dev") for one in ids[20:]}) < 2:
        start = first + 3600.0 * len(ids)
        answers = []
        for step in range(5):
            left = 2700.0 - 600.0 * step
            best = left / 2.5 * (0.8, 1.0, 1.25)[(len(ids) + step) % 3]
            agent, shown = TimeLeft(best / 2, best, best * 2), TimeLeft(best, best * 2, best * 4)
            answers.append((start + 3000.0 - left, answer(agent, shown)))
        ids.append(persist_run(start, start + 3000.0, *answers))
    return ids


class CtrlCThenHeld(ScriptedHandler):
    """A model whose first request is a Ctrl-C of the main thread, answered at ``release``.

    The reply is held half a minute at most: a replay that waits for the run it was
    interrupted in then gets it, and the run goes on to its next request.
    """

    asked = threading.Event()
    release = threading.Event()

    def do_POST(self) -> None:  # noqa: N802
        if not self.asked.is_set():
            self.asked.set()
            signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)
            self.release.wait(30)
        with contextlib.suppress(OSError):  # the run that asked hung up
            super().do_POST()


@pytest.fixture
def python_ctrl_c() -> Iterator[None]:
    """Python's own handler of a Ctrl-C: a run in the background of a shell inherits it ignored."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _ctrl_c_as_the_fourth_run_is_submitted(
    submitted: Iterator[int], log: Path, frame_locals: dict[str, Any],
) -> bool:
    """``Pause`` matcher that holds nothing: the Ctrl-C of a replay that is submitting its runs.

    It lands as the fourth is submitted, once the first has entered its script (*log* is there).
    """
    if frame_locals["fn"] is eta_judge._ask_on_worker and next(submitted) == 4:
        deadline = time.monotonic() + 30
        while not log.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        signal.raise_signal(signal.SIGINT)
    return False


def asked_again(
    name: str, actual_s: float, logged: float, agent: float = 0.0, sea: float = 0.0,
) -> dict[str, Any]:
    """Return an ``ask_again`` result whose estimates have these most likely values (0: none)."""
    return {
        "id": name, "actual_s": actual_s, "cost": 0.124,
        "logged": [logged / 2, logged, logged * 2],
        "agent": [agent / 2, agent, agent * 2] if agent else None,
        "sea": [sea / 2, sea, sea * 2] if sea else None,
    }


def test_restate_writes_the_corrected_sentence_that_split_reads_back() -> None:
    content, text = "<p>Half of the tests ran.</p>", answer(AGENT, SHOWN)
    assert text == (
        "<p>Half of the tests ran. Time left: 9-41 min, most likely 19 min "
        "(uncorrected estimate 8-20 min, most likely 12 min).</p>"
    )
    assert time_left.split(text) == Split(content, True, SHOWN, AGENT)
    assert time_left.split(answer(AGENT)) == Split(content, True, AGENT, None)
    # An agent that copied an earlier echo: the new echo comes first and is the one read.
    assert time_left.split(time_left.restate(text, AGENT)).agent == SHOWN
    # The sentence keeps its place, its markup and what the agent added to it; the echo
    # states the agent's numbers in the agent's units.
    marked = (
        "<p>Tests ran.</p><p><b>Time left:</b> 480 s to 0.5&nbsp;h, most likely <i>12</i> mi&#110;"
        " (if the review passes).</p>"
    )
    long = TimeLeft(90.0, 5430.0, 7200.0)  # one decimal under 100 minutes, none from there on
    restated = time_left.restate(marked, long)
    assert restated == (
        "<p>Tests ran.</p><p><b>Time left:</b> 1.5 min to 120&nbsp;min, most likely <i>90.5</i> min"
        " (uncorrected estimate 480 s-0.5 h, most likely 12 min) (if the review passes).</p>"
    )
    kept = time_left.split(marked).content
    assert time_left.split(restated) == Split(kept, True, long, TimeLeft(480.0, 720.0, 1800.0))
    # An echo whose numbers are no estimate is none.
    assert time_left.split(restated.replace("480 s", "4800 s")) == Split(kept, True, long, None)
    for stated in ("<p>No sentence.</p>", UNKNOWN, answer(AGENT).replace("8-20", "20-8")):
        with pytest.raises(ValueError, match="states no estimate"):
            time_left.restate(stated, SHOWN)
    for bad in (TimeLeft(5.0, 1.0, 9.0), TimeLeft(-1.0, 1.0, 9.0), TimeLeft(1.0, 2.0, 4e7)):
        with pytest.raises(ValueError, match="not an estimate"):
            time_left.restate(answer(AGENT), bad)
    # Two decimals under one minute and none from 100 minutes on (99.96 minutes are 100); no
    # zero ends a number and -0.0 has no sign.
    for estimate, sentence in (
        (TimeLeft(0.5, 1.0, 2.0), "0.01-0.03 min, most likely 0.02 min"),
        (TimeLeft(-0.0, 30.0, 600.0), "0-10 min, most likely 0.5 min"),
        (TimeLeft(5997.5, 6040.0, 6100.0), "100-102 min, most likely 101 min"),
    ):
        assert f"Time left: {sentence} (uncorrected" in time_left.restate(answer(AGENT), estimate)
    assert time_left.stated(TimeLeft(0.5, 61.0, 6100.0)) == TimeLeft(0.01 * 60.0, 60.0, 6120.0)
    # What the sentence states of an estimate is what split reads back, itself an estimate
    # that is stated as it is: around every change of the rounding and at both ends.
    seconds = (
        -0.0, 0.0, 0.2, 0.3, 0.5, 2.0, 15.0, 59.69, 59.7, 60.0, 63.0, 90.0, 5993.9, 5997.0,
        6000.0, 6030.0, 86400.0, 31535970.0, 31536000.0,
    )
    for numbers in itertools.combinations_with_replacement(seconds, 3):
        estimate = TimeLeft(*numbers)
        shown = time_left.stated(estimate)
        assert time_left.split(time_left.restate(answer(AGENT), estimate)).estimate == shown
        assert time_left.is_estimate(shown) and time_left.stated(shown) == shown


def test_predictions_are_one_observation_per_estimate_that_states_numbers() -> None:
    start = float(int(time.time())) - 7200.0
    task = persist_run(start, start + 3000.0, machine="vm-b")  # a task a sync copied in
    for begin, end in ((100.0, 500.0), (550.0, 1100.0), (1300.0, 0.0)):  # the last still runs
        persist_task(
            "Review", (), "reviewed" if end else None, parent_task_id=task,
            startTs=int((start + begin) * 1000), endTs=int((start + end) * 1000) if end else 0,
        )
    text = answer(AGENT, SHOWN)
    first = persist_estimate(task, start + 600.0, text, took=45.0, model="model-b", cost=0.25)
    persist_estimate(task, start + 900.0, UNKNOWN)
    persist_estimate(task, start + 1000.0, "<p>Still running the tests.</p>")
    plain = answer(TimeLeft(360.0, 600.0, 900.0))
    legacy = persist_estimate(task, start + 1200.0, plain, legacy=True)
    # The slow one was still being answered when the next was asked for, between two seconds.
    slow = persist_estimate(task, start + 1210.0, text, took=590.5)
    bare = persist_estimate(task, start + 1800.25, answer(TimeLeft(300.0, 420.0, 600.0)))
    twins = {persist_estimate(task, start + 2200.0, text, took=took) for took in (5.0, 7.0)}
    # Two more that name one instant, each answered within the millisecond it names.
    at_once = {persist_estimate(task, start + 2300.0, text, took=0.0) for _ in range(2)}
    persist_estimate("f" * 32, start + 2000.0, text)  # about a task the history does not hold
    persist_estimate(task, start + 2100.0, text, named="{task_id}")  # the id nobody filled in
    persist_estimate(task, start + 2350.0, text, endTs=0)  # its run has no end: no answer yet
    ago = time.time() - 100 * 86400.0
    old = persist_estimate(task, start + 2400.0, text, timestamp=ago)
    made = eta_observations.predictions()
    assert [one["id"] for one in made[:4]] == [first, legacy, slow, bare]
    assert {one["id"] for one in made[4:6]} == twins
    assert {one["id"] for one in made[6:]} == at_once and len(made) == 8
    assert made[0] == {
        "task_id": task, "asked_at": start + 600.0, "elapsed_s": 600.0,
        "low_s": 480.0, "best_s": 720.0, "high_s": 1200.0,
        "update_index": 0, "prev_best_s": 0.0, "prev_asked_at": 0.0,
        "is_subagent": False, "is_cron": False, "sea": "", "prompt_chars": len(PROMPT),
        "children": 2, "children_running": 1, "machine": "vm-b",
        "id": first, "answered_at": start + 645.0, "model": "model-b", "cost": 0.25,
        "shown_low_s": 540.0, "shown_best_s": 1140.0, "shown_high_s": 2460.0,
        "ended_at": start + 3000.0, "success": True, "actual_s": 2400.0,
    }
    keys = (
        "low_s", "shown_low_s", "shown_best_s", "shown_high_s", "update_index", "prev_best_s",
        "prev_asked_at", "elapsed_s", "children", "children_running", "actual_s",
    )
    wider = eta_observations.LEGACY_WIDENING
    assert [made[1][key] for key in keys] == [
        360.0, 360.0 / wider, 600.0, 900.0 * wider, 1, 720.0, start + 600.0, 1200.0, 2, 0, 1800.0,
    ]
    assert [made[3][key] for key in keys] == [
        300.0, 300.0, 420.0, 600.0, 2, 600.0, start + 1200.0, 1800.25, 3, 1, 1199.75,
    ]
    # The task's estimates that had been answered before then: neither the slow one for the
    # one asked before its answer, nor either of two that name one instant for the other,
    # answered in that very millisecond or later.
    earlier = [[one[key] for key in keys[4:7]] for one in made[2:]]
    assert earlier == (
        [[2, 600.0, start + 1200.0]] * 2 + [[4, 420.0, start + 1800.25]] * 2
        + [[6, 720.0, start + 2200.0]] * 2
    )
    answered = [one["answered_at"] - one["asked_at"] for one in made]
    assert answered[:4] == [45.0, 1.0, 590.5, 1.0] and sorted(answered[4:6]) == [5.0, 7.0]
    assert answered[6:] == [0.0, 0.0]
    # One more within 200 days, and still none of the run that has no end.
    back = eta_observations.predictions(days=200.0)
    assert len(back) == 9 and back[8]["id"] == old
    assert (back[8]["answered_at"], back[8]["update_index"]) == (start + 2401.0, 8)
    # An estimate about to be made is described by the values earlier ones were scored on.
    for one in back:
        agent = TimeLeft(one["low_s"], one["best_s"], one["high_s"])
        known = eta_observations.query(made, task, one["asked_at"], agent)
        assert known == {key: one[key] for key in eta_observations.QUERY_KEYS}
    assert eta_observations.query(made, "0" * 32, start, AGENT) is None


def test_predictions_are_read_at_once_next_to_a_thread_that_computes() -> None:
    """The read waits for the interpreter lock a few times, not once per estimate.

    A computing thread gives the lock up after a switch interval, made 50 ms here: one wait
    for each of the 100 estimates would take 5 s.
    """
    now = time.time()
    persist_run(now - 900, now - 60, *[(now - 800 + n, answer(AGENT)) for n in range(100)])
    done = threading.Event()

    def compute() -> None:
        while not done.is_set():
            sum(range(1000))

    interval = sys.getswitchinterval()
    busy = threading.Thread(target=compute, daemon=True)
    sys.setswitchinterval(0.05)
    try:
        busy.start()
        began = time.monotonic()
        found = eta_observations.predictions()
        took = time.monotonic() - began
    finally:
        done.set()
        sys.setswitchinterval(interval)
        busy.join()
    assert len(found) == 100 and took < 2.5


def test_estimates_made_at_once_share_the_read_that_waits_for_its_turn() -> None:
    """Callers join a read of the same rows that has not begun, never one that has.

    The joined read finds what was recorded before they asked.  A read of other rows is
    another one.  A script that changes its rows changes no other run's.
    """

    class InPlace(eta_sea.EtaSea):
        def calibrate(self, known: dict[str, Any], past: list[dict[str, Any]]) -> TimeLeft:
            for one in past:
                one["actual_s"] /= 60.0
            return TimeLeft(60.0, 60.0 * past[0]["actual_s"], 6e4)

    now = time.time()
    every, nobody = persistence._EVERY_ROW, ("AND user = ?", ["nobody"])
    with Pause(eta_observations.predictions.__code__, lambda _locals: True) as begun:
        first = eta_observations.reading(every)
        assert begun.paused.wait(10)
        second = eta_observations.reading(every)
        persist_run(now - 900, now - 60, (now - 660, answer(AGENT)))
        third, others = eta_observations.reading(every), eta_observations.reading(nobody)
        assert first is not second and second is third and others is not second
    assert [one["actual_s"] for one in second.result(10)] == [pytest.approx(600.0, abs=0.01)]
    assert others.result(10) == []

    running = persist_run(now - 300, 0)
    for _run in range(2):
        sea = InPlace()
        sea.history = second
        assert sea.corrected(running, now, AGENT).best == pytest.approx(600.0, abs=0.01)


def test_a_stop_of_one_estimate_leaves_the_read_it_shares_to_the_others() -> None:
    """The stopped run raises; the read it waited for ends, and so does the next one."""
    now = time.time()
    running = persist_run(now - 300, 0)
    ended: list[type[BaseException]] = []

    def estimate() -> None:
        try:
            sea.corrected(running, now, AGENT)
        except KeyboardInterrupt as stop:
            ended.append(type(stop))

    sea = eta_sea.EtaSea()
    with Pause(eta_observations.predictions.__code__, lambda _locals: True) as begun:
        shared = sea.history = eta_observations.reading(persistence._EVERY_ROW)
        assert begun.paused.wait(10)
        run = threading.Thread(target=estimate)
        run.start()
        assert run.ident is not None
        while "result_interruptible" not in {  # until it waits for the read
            frame.f_code.co_name for frame, _line in traceback.walk_stack(
                sys._current_frames().get(run.ident))
        }:
            assert run.is_alive()
            time.sleep(0.01)
        inject_async_exception(run.ident, KeyboardInterrupt)
        run.join(10)
        assert ended == [KeyboardInterrupt] and not shared.done()
    assert shared.result(10) == eta_observations.reading(persistence._EVERY_ROW).result(10)


def test_a_target_is_a_task_and_the_millisecond_it_is_asked_about_at() -> None:
    at, task = 1_700_000_000.0, "0123456789abcdef" * 2
    # The first whole millisecond that is not before the moment.
    parts = (0.0, 0.0004, 0.25, 0.9991)
    assert [eta_observations.instant(at + part) for part in parts] == [
        at, at + 0.001, at + 0.25, at + 1.0,
    ]
    # Never one before it, and an instant is itself: also for a moment one float under or
    # over a whole millisecond, whose product with 1000 rounds to that millisecond for many.
    for thousandth in range(0, 1000, 7):
        whole = (1_797_000_000_000 + thousandth) / 1000.0
        under, over = math.nextafter(whole, 0.0), math.nextafter(whole, math.inf)
        found = [eta_observations.instant(moment) for moment in (under, whole, over)]
        assert found == [whole, whole, (1_797_000_000_001 + thousandth) / 1000.0]
        # A clock reading lies in the millisecond its digits name, never in the next one.
        before = (1_797_000_000_000 + thousandth - 1) / 1000.0
        cut = [eta_observations.millisecond(repr(moment)) for moment in (under, whole, over)]
        assert cut == [before, whole, whole]
    read = [eta_observations.millisecond(text) for text in ("1700000000", "1700000000.2509")]
    assert read == [at, at + 0.25]
    assert eta_observations.target_text(task, at + 0.25) == f"{task} as of 1700000000.250"
    # Nine to eleven digits of seconds and their decimals: a finer instant is read whole.
    stamps = (
        "170000000", "17000000000", "1700000000.5", "1700000000.25", "1700000000.125",
        "1700000000.2504",
    )
    for who in (task, "{task_id}"):  # the id the daemon has yet to fill in names a target too
        for stamp in stamps:
            named = eta_observations.TARGET.search(f"/eta {who} as of {stamp}.")
            assert named is not None and named.groups() == (who, stamp)
    # Eight digits, twelve digits and an id one character short name none.
    for who, stamp in ((task, "17000000"), (task, "170000000000"), (task[1:], "1700000000")):
        assert eta_observations.TARGET.search(f"/eta {who} as of {stamp}.") is None


def test_history_is_the_estimates_of_tasks_that_finished_successfully_by_then() -> None:
    start = float(int(time.time())) - 7200.0
    text = answer(AGENT, SHOWN)
    # The second estimate of the slow task was asked for after its end.
    slow = persist_run(start, start + 3000.0, (start + 600.0, text), (start + 3100.0, text))
    fast = persist_run(start + 100.0, start + 2000.0, (start + 700.0, text))
    persist_run(start, start + 2500.0, (start + 800.0, text), success=False)
    persist_run(
        start, 0.0, (start + 900.0, text), parent_task_id=slow, is_cron=True, sea="coding_sea",
    )
    # Still being answered when its task ended: a scored estimate once its answer was there.
    brief = persist_run(start, start + 110.0)
    persist_estimate(brief, start + 100.0, text, took=60.0)
    short = persist_run(start, start + 130.0, (start + 60.0, text))
    made = eta_observations.predictions()
    asked = [one["asked_at"] - start for one in made]
    assert asked == [60.0, 100.0, 600.0, 700.0, 800.0, 900.0, 3100.0]
    scored = [
        (one["task_id"], one["actual_s"], eta_observations.known_at(one) - start)
        for one in eta_observations.history(made, float("inf"))
    ]
    assert scored == [
        (short, 70.0, 130.0), (brief, 10.0, 160.0), (fast, 1300.0, 2000.0), (slow, 2400.0, 3000.0),
    ]
    known = [
        [one["task_id"] for one in eta_observations.history(made, start + before)]
        for before in (120.0, 159.0, 160.0, 1999.0, 2000.0)
    ]
    assert known == [[], [short], [short, brief], [short, brief], [short, brief, fast]]
    last = made[5]  # the running task's: a scheduled sub-agent
    assert (last["ended_at"], last["actual_s"], last["success"]) == (0.0, 0.0, False)
    assert (last["is_subagent"], last["is_cron"], last["sea"]) == (True, True, "coding_sea")


def test_every_task_is_on_one_side_of_the_split() -> None:
    ids = [f"{number:032x}" for number in range(500)]
    held = [task_id for task_id in ids if eta_judge.in_split(task_id, "heldout")]
    assert all(eta_judge.in_split(task_id, "all") for task_id in ids)
    assert [task_id for task_id in ids if not eta_judge.in_split(task_id, "dev")] == held
    # About one in five, and the same ones at every run: the side is a property of the id.
    assert len(held) == 103 and [int(task_id, 16) for task_id in held[:4]] == [5, 6, 11, 17]


def test_measure_scores_the_most_likely_value_and_the_range() -> None:
    assert eta_judge.measure([]) == {"n": 0}
    # ln(most likely / real): ln(2/3), ln(1/8), ln 6.  The first range (ln 4 wide) holds its
    # real finish; the second (ln 2 wide) ends ln 4 under it and the third (ln 3 wide)
    # starts ln 3 over it, which counts ten times.
    scored = [
        (TimeLeft(60.0, 120.0, 240.0), 180.0), (TimeLeft(60.0, 60.0, 120.0), 480.0),
        (TimeLeft(300.0, 600.0, 900.0), 100.0),
    ]
    assert eta_judge.measure(scored) == {
        "n": 3, "mean_log_error": 1.426, "range_score": 9.342, "error": 6.0, "within_2x": 0.333,
        "coverage": 0.333, "width": 3.0, "bias": 0.667, "spread": 1.29,
    }
    # A time under one second counts as one second, in the range too.
    assert eta_judge.measure([(TimeLeft(0.5, 0.5, 0.5), 0.25)]) == {
        "n": 1, "mean_log_error": 0.0, "range_score": 0.0, "error": 1.0, "within_2x": 1.0,
        "coverage": 1.0, "width": 1.0, "bias": 1.0, "spread": 0.0,
    }
    # Twice and half the real time are within a factor of two of it; a second more is not.
    close = [(TimeLeft(1.0, best, 900.0), 60.0) for best in (120.0, 30.0, 121.0)]
    assert eta_judge.measure(close)["within_2x"] == 0.667


def shown_estimate(
    task_id: str, asked_at: float, actual_s: float, estimate: TimeLeft, took: float = 0.0,
    elapsed_s: float = 3600.0,
) -> dict[str, Any]:
    """Return a scored estimate as :func:`eta_judge.panel` takes it, answered after *took* s.

    Its task had run for *elapsed_s* when it was asked for: an hour unless the test says
    otherwise, so the panel asks for the next one half an hour later.
    """
    return {
        "task_id": task_id, "asked_at": asked_at, "answered_at": asked_at + took,
        "actual_s": actual_s, "estimate": estimate, "elapsed_s": elapsed_s,
    }


def minute_off(estimate: TimeLeft, age_s: float, left_s: float) -> float:
    """Return how far off the panel is showing *estimate*, *age_s* old, *left_s* from the end."""
    return abs(math.log(max(aged(estimate, age_s).best, 60.0) / max(left_s, 60.0)))


def test_panel_scores_the_time_left_shown_at_every_minute_of_a_task() -> None:
    assert eta_judge.panel([]) == {"tasks": 0}
    good, far = TimeLeft(900.0, 1830.0, 3600.0), TimeLeft(30.0, 6000.0, 9000.0)
    young = TimeLeft(100.0, 300.0, 900.0)
    items = [
        # Task a ends at 1830.  Its panel shows the first estimate, aged, for 30 minutes and
        # the one asked for at 1800 for the last; the refresh at 600 is not at the panel's pace.
        shown_estimate("a", 1800.0, 30.0, far),
        shown_estimate("a", 600.0, 1230.0, far),
        shown_estimate("a", 0.0, 1830.0, good),
        # Task b: one minute, 6000 s shown with 50 s left, which count as a minute.
        shown_estimate("b", 0.0, 50.0, far),
        # Task c: an estimate answered after its task ended was never shown.
        shown_estimate("c", 100.0, 20.0, good, took=30.0),
        # Task d: 20 s shown with 40 s left read "less than a minute" both: no error.
        shown_estimate("d", 0.0, 40.0, TimeLeft(5.0, 20.0, 30.0)),
        # Task e is asked about from its start and ends 330 s into it.  An estimate stays
        # fresh for as long as its task had run, two minutes at least: the panel shows the
        # ones asked for 15, 150 and 295 s into the task (the last 145 s after the one
        # before it, within the slack of PANEL_PACE on its 150 s), and those at 60 and
        # 250 s are not at its pace.
        shown_estimate("e", 5015.0, 315.0, young, elapsed_s=15.0),
        shown_estimate("e", 5060.0, 270.0, far, elapsed_s=60.0),
        shown_estimate("e", 5150.0, 180.0, young, elapsed_s=150.0),
        shown_estimate("e", 5250.0, 80.0, far, elapsed_s=250.0),
        shown_estimate("e", 5295.0, 35.0, young, elapsed_s=295.0),
    ]
    a_off = [minute_off(good, 60.0 * at, 1830.0 - 60.0 * at) for at in range(30)]
    a_off.append(math.log(100.0))
    # Fresh, the first estimate was exact.  Aged it is not: it cannot know the end is near.
    assert a_off[0] == 0.0 and 2.0 < a_off[29] < 2.5
    # Task e's six minutes: the age of the estimate on the panel and the real time left.
    e_shown = [(0.0, 315.0), (60.0, 255.0), (120.0, 195.0), (45.0, 135.0), (105.0, 75.0)]
    e_off = [minute_off(young, age, left) for age, left in [*e_shown, (20.0, 15.0)]]
    assert max(e_off) < math.log(10.0)  # none of them is off by a factor of ten
    assert eta_judge.panel(items) == {
        "tasks": 4, "minutes": 39,
        "panel_error": round((sum(a_off) / 31 + math.log(100.0) + 0.0 + sum(e_off) / 6) / 4, 3),
        "minute_error": round((sum(a_off) + math.log(100.0) + sum(e_off)) / 39, 3),
        "off_10x": round(2 / 39, 3),
    }


def test_backtest_scores_the_estimates_with_enough_history_before_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    late = synthetic_history()[20:]  # MIN_HISTORY scored estimates precede the 21st task's
    made = eta_observations.predictions()
    assert eta_judge.script("") == eta_observations.PREDICTOR_SCRIPT
    items = eta_judge.backtest("", made, "all")
    assert len(items) == 5 * len(late) and {one["task_id"] for one in items} == set(late)
    report = eta_judge.backtest_report(items)
    assert report["tasks"] == len(late) and report["agent"]["n"] == report["sea"]["n"] == len(items)
    assert report["sea"]["mean_log_error"] < report["agent"]["mean_log_error"]
    # The panel showed the first, the second and the fourth estimate of a task, asked for
    # 300, 900 and 2100 s into it (the third and the fifth follow the one before them more
    # closely than its pace), from the first answer, 301 s into the 3000, to the end: 45 minutes.
    assert (report["panel"]["tasks"], report["panel"]["minutes"]) == (len(late), 45 * len(late))
    assert 0.0 < report["panel"]["panel_error"] < 1.0
    assert eta_judge.main(["backtest", "--split", "all"]) == 0
    assert json.loads(capsys.readouterr().out) == report
    # What the judge scores is what the SEA itself makes of the agent's estimate then.
    for one in items:
        agent = TimeLeft(one["low_s"], one["best_s"], one["high_s"])
        shown = eta_sea.EtaSea().corrected(one["task_id"], one["asked_at"], agent)
        assert time_left.stated(shown) == one["estimate"]
    # An estimate is scored on its task's side.
    held = eta_judge.backtest("", made, "heldout")
    assert all(eta_judge.in_split(one["task_id"], "heldout") for one in held)
    assert 0 < len(held) == len(items) - len(eta_judge.backtest("", made, "dev"))
    # A script whose correction is no estimate is scored as the agent's own, which counts as
    # the sentence states it: 11.25 minutes are 11.2.
    path = write_sea(tmp_path, BROKEN_SEA)
    assert eta_judge.script(path) == Path(path).resolve()
    broken = eta_judge.backtest(path, made, "all")
    own = [time_left.stated(TimeLeft(one["low_s"], one["best_s"], one["high_s"])) for one in broken]
    assert [one["estimate"] for one in broken] == own and len(broken) == len(items)
    assert (broken[0]["low_s"], own[0]) == (675.0, TimeLeft(11.2 * 60.0, 1350.0, 2700.0))
    # A script is loaded anew for every estimate, so each call is its first, and is handed
    # the history known then: an estimate of the first hour whose answer was there in the
    # 23rd counts from then on.  Its 61 seconds are stated as one minute.
    first = made[0]["asked_at"] - 300.0
    quick = persist_run(first + 10.0, first + 100.0)
    persist_estimate(quick, first + 50.0, answer(AGENT), took=22 * 3600.0 + 950.0)
    path = write_sea(tmp_path, SCRIPTED_SEA.format(result=COUNTED), "counted")
    counted = eta_judge.backtest(path, eta_observations.predictions(), "all")
    known = [5 * (20 + at // 5) + (at >= 12) for at in range(len(items))]
    assert [one["estimate"] for one in counted] == [TimeLeft(60.0, 60.0, 60.0 * n) for n in known]
    # A result that is no TimeLeft fails the judge as it fails the SEA's own run.
    path = write_sea(tmp_path, SCRIPTED_SEA.format(result="(60.0, 120.0, 240.0)"), "tuple")
    with pytest.raises(AttributeError, match="low"):
        eta_judge.backtest(path, made, "all")
    # The history a script is handed is a copy of its own: rows changed in place are changed
    # for no later estimate (each is made of the same first row), split or script.
    path = write_sea(tmp_path, SCRIPTED_SEA.format(result=IN_MINUTES), "minutes")
    before = copy.deepcopy(made)
    in_minutes = eta_judge.backtest(path, made, "all")
    oldest = eta_observations.history(made, math.inf)[0]
    whole = time_left.stated(TimeLeft(60.0, oldest["actual_s"], 6e4))
    assert {one["estimate"] for one in in_minutes} == {whole} and made == before


def test_moments_are_one_per_task_and_the_same_at_every_call() -> None:
    ids = synthetic_history()
    made = eta_observations.predictions()
    five = eta_judge.moments(made, "all", 5)
    assert len(five) == 5 == len({one["task_id"] for one in five})
    assert eta_judge.moments(made, "all", 5) == five
    every = eta_judge.moments(made, "all", 1000)
    assert every[:5] == five and sorted(one["task_id"] for one in every) == sorted(ids[20:])
    held = eta_judge.moments(made, "heldout", 1000)
    assert held == [one for one in every if eta_judge.in_split(one["task_id"], "heldout")]


def test_scorecard_reports_scored_estimates_by_group(capsys: pytest.CaptureFixture[str]) -> None:
    n = len(synthetic_history())
    start = time.time() - 7200.0
    persist_run(start, start + 3000.0, (start + 600.0, answer(AGENT, SHOWN)), success=False)
    card = eta_judge.scorecard(eta_observations.predictions())
    assert (card["estimates"], card["scored"], card["tasks"]) == (5 * n + 1, 5 * n, n)
    assert card["agent"]["n"] == card["shown"]["n"] == card["scored"]
    # The agent's most likely value is 0.4 of the real time left; the one shown is twice it.
    assert (card["agent"]["bias"], card["shown"]["bias"]) == (0.4, 0.8)
    assert card["shown"]["mean_log_error"] < card["agent"]["mean_log_error"]
    assert (card["panel"]["tasks"], card["panel"]["minutes"]) == (n, 45 * n)
    assert list(card["by_stage"]) == ["0-33% of the run", "33-67% of the run", "67-100% of the run"]
    assert [*card["by_size"], *card["by_model"]] == ["00-10 min", "10-60 min", "model-a"]
    for name in ("by_stage", "by_size", "by_model", "by_day"):
        groups = card[name].values()
        assert sum(group["agent"]["n"] for group in groups) == card["scored"]
        assert all(set(group[who]) == set(eta_judge.BRIEF) for group in groups for who in group)
    assert eta_judge.main(["scorecard", "--days", "30"]) == 0
    assert json.loads(capsys.readouterr().out) == card


def test_the_commands_report_a_history_without_a_scored_estimate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    file = str(eta_observations.PREDICTOR_SCRIPT)
    assert eta_judge.main(["backtest", "--sea", file, "--split", "heldout"]) == 0
    none = {"n": 0}
    assert json.loads(capsys.readouterr().out) == {
        "tasks": 0, "agent": none, "sea": none, "panel": {"tasks": 0},
    }
    # A history without a scored estimate has no moment to ask at: no model is asked.
    assert eta_judge.main(["replay", "--sea", file, "--split", "dev", "--n", "40"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "moments": 0, "answered": 0, "cost": 0, "logged": none, "agent": none, "sea": none,
        "agent_vs_logged": none | {"lost": 0, "gained": 0},
    }
    # The answers a replay keeps replace the file whole: a reader that opened the ones kept
    # before (a ``replay --against`` them) reads those, not a file emptied or filled under it.
    # (Windows replaces no file that is open: there the replay waits for the reader to close.)
    kept, earlier = tmp_path / "kept.json", {"items": [], "earlier": True}
    kept.write_text(json.dumps(earlier), "utf-8")
    keep = ["replay", "--sea", file, "--out", str(kept)]
    if sys.platform != "win32":
        with kept.open(encoding="utf-8") as reader:
            assert eta_judge.main(keep) == 0
            assert json.load(reader) == earlier
    # Replays that read the kept answers while others replace them read them whole, each one:
    # also on Windows, where the file cannot be opened, or is not there, for an instant of a
    # replacement, which the read waits out (review of S4-9).
    compare = ["replay", "--sea", file, "--against", str(kept)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(eta_judge.main, [keep, compare] * 12)) == [0] * 24
    capsys.readouterr()
    assert eta_judge.main(keep) == 0
    report = json.loads(capsys.readouterr().out)
    assert json.loads(kept.read_text("utf-8")) == report | {"items": []}


def test_replay_report_scores_the_answers_and_pairs_them_with_another_replay() -> None:
    items = [
        asked_again("a", 600.0, logged=200.0, agent=600.0, sea=900.0),
        asked_again("b", 1200.0, logged=1200.0, agent=1800.0, sea=1800.0),
        asked_again("c", 100.0, logged=100.0),  # the run stated no estimate
    ]
    report = eta_judge.replay_report(items, [])
    assert (report["moments"], report["answered"], report["cost"]) == (3, 2, 0.37)
    assert report["logged"] == eta_judge.measure(
        [(TimeLeft(100.0, 200.0, 400.0), 600.0), (TimeLeft(600.0, 1200.0, 2400.0), 1200.0)],
    )
    # |ln(most likely / real)|: logged ln 3 and 0, the agent's 0 and ln 1.5, the SEA's ln 1.5 twice.
    assert (report["agent"]["mean_log_error"], report["sea"]["mean_log_error"]) == (0.203, 0.405)
    # Over all three moments: the one without an estimate now had one then, and is lost.
    changed = {"n": 2, "lost": 1, "gained": 0, "mean": -0.347, "stderr": 0.752}
    assert report["agent_vs_logged"] == changed
    assert "agent_vs_against" not in report and "sea_vs_against" not in report
    # How long the runs took: of the runs that were timed (a replay kept earlier has none).
    assert "seconds_median" not in report and "seconds_p90" not in report
    timed = [one | {"seconds": took} for one, took in zip(items, (4.0, 9.5, 2.25), strict=True)]
    waited = eta_judge.replay_report(timed, [])
    assert (waited["seconds_median"], waited["seconds_p90"]) == (4.0, 9.5)
    assert {key: waited[key] for key in report} == report
    kept = [
        asked_again("a", 600.0, logged=200.0, agent=600.0, sea=1800.0),
        asked_again("b", 1200.0, logged=1200.0, agent=3600.0, sea=1200.0),
    ]
    paired = eta_judge.replay_report(items, kept)
    closer = {"n": 2, "lost": 0, "gained": 0, "mean": -0.347, "stderr": 0.347}
    assert paired["agent_vs_against"] == closer
    assert paired["sea_vs_against"] == closer | {"mean": -0.144, "stderr": 0.549}
    # Only "a" pairs up: "b" was not asked then, "c" stated no estimate, "z" is not asked now.
    others = [kept[0], asked_again("c", 100.0, logged=100.0), asked_again("z", 9.0, 9.0, 9.0, 9.0)]
    lone = eta_judge.replay_report(items, others)
    assert lone["agent_vs_against"] == lone["sea_vs_against"] == {"n": 1, "lost": 0, "gained": 0}
    # A replay that answers fewer of the moments than the one it is compared with lost them,
    # and the other way round gained them.
    fuller = [*kept, asked_again("c", 100.0, logged=100.0, agent=100.0, sea=100.0)]
    assert eta_judge.replay_report(items, fuller)["agent_vs_against"] == closer | {"lost": 1}
    more = eta_judge.replay_report(fuller, items)
    assert more["agent_vs_against"] == closer | {"gained": 1, "mean": 0.347}


def test_replay_asks_the_script_again_at_moments_of_finished_tasks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    synthetic_history()
    # An estimate of the /ask agent's, made between two milliseconds a day before the others.
    early = float(int(time.time())) - 4 * 86400.0
    odd = persist_run(early, early + 3000.0)
    persist_estimate(odd, early + 600.2504, answer(AGENT), legacy=True, model=MODEL)
    made = eta_observations.predictions()
    first, second = eta_judge.moments(made, "all", 2)
    ask = tool_call_body("task_context", {"task_id": first["task_id"]}, 500)
    ask_odd = tool_call_body("task_context", {"task_id": odd}, 500)
    told = finish_body(answer(AGENT))
    kept, rerun = tmp_path / "kept.json", tmp_path / "rerun.json"
    for bad in (["--n", "0"], ["--n", "-1"], ["--jobs", "0"]):  # no whole number above 0
        with pytest.raises(SystemExit) as refused:
            eta_judge.main(["replay", *bad])
        assert refused.value.code == 2
    cap = eta_judge.REPLAY_BUDGET_USD
    more: dict[str, dict[str, Any]] = {
        "local": {}, "costly": {"max_budget": 2 * cap},
        "own": {"model": MODEL, "max_budget": cap / 2},
    }
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"items": [{"id": first["id"]}]}), "utf-8")
    with serve([ask, told, finish_body(UNKNOWN), ask, told, ask_odd, told]) as (url, requests):
        sea, costly, own = (
            write_sea(tmp_path, LOCAL_SEA.format(url=url, more=more[name]), name) for name in more
        )
        options = ["--split", "all", "--jobs", "1", "--model"]
        argv = ["replay", "--sea", costly, *options, MODEL]
        # Refused before any run is paid for: a kept replay that is not there, and one whose
        # answers the report cannot read.
        with pytest.raises(FileNotFoundError):
            eta_judge.main([*argv, "--against", str(rerun)])
        with pytest.raises(KeyError, match="sea"):
            eta_judge.main([*argv, "--against", str(broken)])
        assert requests == []
        assert eta_judge.main([*argv, "--n", "2", "--out", str(kept)]) == 0
        report = json.loads(capsys.readouterr().out)
        # The model a script sets answers in the place of the one asked for.
        argv = ["replay", "--sea", own, *options, "model-z", "--n", "1"]
        assert eta_judge.main([*argv, "--against", str(kept), "--out", str(rerun)]) == 0
        again = json.loads(capsys.readouterr().out)
        # An estimate of the /ask agent's is asked about again as of the millisecond its row
        # was created in; with no model asked for, the one that answered then is asked.
        floored = eta_judge.ask_again(Path(sea), "", made[0])
    saved = json.loads(kept.read_text("utf-8"))
    one, other = saved.pop("items")
    assert saved == report
    assert (report["moments"], report["answered"]) == (2, 1)
    assert report["agent_vs_logged"] == {"n": 1, "lost": 1, "gained": 0}
    # The first moment: the agent's own numbers, and what the history known then made of them.
    moment = ("id", "task_id", "asked_at", "actual_s")
    assert [one[key] for key in moment] == [first[key] for key in moment]
    assert (one["model"], one["error"], one["agent"]) == (MODEL, "", [*AGENT])
    assert one["logged"] == [first["low_s"], first["best_s"], first["high_s"]]
    assert 1.5 * AGENT.best < one["sea"][1] < 2.5 * AGENT.best and one["cost"] > 0
    # Each run is timed and its answer kept: the corrected one, as the user reads it.
    assert 0 < one["seconds"] <= report["seconds_p90"] and report["seconds_median"] > 0
    assert time_left.split(one["answer"]).estimate == tuple(one["sea"])
    assert time_left.split(other["answer"]).estimate is None and other["answer"]
    corrected = eta_sea.EtaSea().corrected(first["task_id"], first["asked_at"], AGENT)
    assert one["sea"] == [*time_left.stated(corrected)]
    # The agent was asked about the task as it stood at that instant.
    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(first["asked_at"]))
    context = tool_results(requests[1])[0]
    assert "Status: running" in context and f"Now: {stamp}" in context
    # A run's budget is the cap of a replayed run: for the script that set itself twice as
    # much and the one that set none; the one that set half of it ran on its own.
    budgets = [tool_results(requests[n])[0].rsplit("/$", 1)[1][:4] for n in (1, 4, 6)]
    assert budgets == [f"{cap:.2f}", f"{cap / 2:.2f}", f"{cap:.2f}"]
    target = eta_observations.target_text(first["task_id"], first["asked_at"])
    assert target in json.dumps(requests[0]["messages"])
    # The second run stated no estimate; the third is paired with the first, kept in the
    # file, and names the model that answered it: its script's.
    assert (other["id"], other["agent"], other["sea"]) == (second["id"], None, None)
    assert (again["moments"], again["sea"]) == (1, report["sea"])
    assert again["agent_vs_against"] == again["sea_vs_against"] == {"n": 1, "lost": 0, "gained": 0}
    [answered] = json.loads(rerun.read_text("utf-8"))["items"]
    assert (answered["model"], answered["agent"], requests[3]["model"]) == (MODEL, [*AGENT], MODEL)
    # The fourth named the millisecond its moment began in, not the next one.
    assert eta_observations.target_text(odd, early + 600.25) in json.dumps(requests[5]["messages"])
    assert made[0]["asked_at"] == floored["asked_at"] == early + 600.25
    assert (floored["model"], requests[5]["model"]) == (MODEL, MODEL)
    assert floored["agent"] == [*AGENT] and len(requests) == 7
    assert eta_observations.predictions() == made  # a replay leaves no row in the history


@pytest.mark.skipif(sys.platform == "win32", reason="no signal can be sent to one thread")
def test_an_interrupted_replay_stops_the_run_it_was_waiting_for(
    tmp_path: Path, python_ctrl_c: None,
) -> None:
    synthetic_history()
    made = eta_observations.predictions()
    ask = tool_call_body("task_context", {"task_id": made[0]["task_id"]}, 500)
    try:
        with serve([ask, finish_body(answer(AGENT))], CtrlCThenHeld) as (url, requests):
            sea = write_sea(tmp_path, LOCAL_SEA.format(url=url, more={}))
            with pytest.raises(KeyboardInterrupt):
                eta_judge.replay(Path(sea), made, "all", 3, MODEL, 1)
            # The replay is over while its first run's request still waits for its reply:
            # the run was stopped, not waited for, and of the two queued runs neither started.
            assert CtrlCThenHeld.asked.is_set() and requests == []
    finally:
        CtrlCThenHeld.release.set()


def test_a_replay_interrupted_as_it_submits_its_runs_starts_none_of_those_queued(
    tmp_path: Path, python_ctrl_c: None,
) -> None:
    """Review of S4-7: the pool's ``map`` submits every run before it returns the iterator
    whose end cancels the queued ones.  A Ctrl-C during the submission left them to the pool,
    which the replay waits for: each ran its script with the replay's Stop already set."""
    synthetic_history()
    made = eta_observations.predictions()
    first = eta_judge.moments(made, "all", 4)[0]
    log = tmp_path / "runs.log"
    ctrl_c = partial(_ctrl_c_as_the_fourth_run_is_submitted, itertools.count(1), log)
    with serve([finish_body(answer(AGENT))]) as (url, _):
        source = (LOCAL_SEA + LOGGED_RUNS).format(url=url, more={}, log=str(log), broken="")
        sea = write_sea(tmp_path, source)
        with Pause(ThreadPoolExecutor.submit.__code__, ctrl_c), pytest.raises(KeyboardInterrupt):
            eta_judge.replay(Path(sea), made, "all", 4, MODEL, 1)
    # The run under way at the Ctrl-C entered its script; the two queued behind it did not.
    entered = log.read_text("utf-8").splitlines()
    target = eta_observations.target_text(first["task_id"], first["asked_at"])
    assert len(entered) == 1 and target in entered[0], entered


def test_a_replay_run_that_raises_stops_the_others_and_starts_none_queued(
    tmp_path: Path,
) -> None:
    """Audit P154-2: of two runs at a time, the second raised while the first was under way.

    The first went on to its 30 s end unstopped and the queued ones started, each paid for
    and its answer dropped; the replay raised the failure only once the first was over.
    """
    synthetic_history()
    made = eta_observations.predictions()
    targets = [
        eta_observations.target_text(one["task_id"], one["asked_at"])
        for one in eta_judge.moments(made, "all", 4)
    ]
    log = tmp_path / "runs.log"
    with serve([finish_body(answer(AGENT))]) as (url, _):
        source = LOCAL_SEA + LOGGED_RUNS
        sea = write_sea(tmp_path, source.format(url=url, more={}, log=str(log), broken=targets[1]))
        started = time.monotonic()
        with pytest.raises(SeaError, match="broken prompt"):
            eta_judge.replay(Path(sea), made, "all", 4, MODEL, 2)
        assert time.monotonic() - started < 20
    entered = log.read_text("utf-8").splitlines()
    assert len(entered) == 2, entered  # the two runs under way, none of those queued
    assert all(any(target in line for line in entered) for target in targets[:2]), entered


def test_context_as_of_a_past_instant_is_the_task_as_it_stood() -> None:
    start_ms = (int(time.time()) - 600) * 1000
    events = [
        {"type": "tool_result", "content": f"step {n} done", "ts": start_ms + n * 60_000}
        for n in (1, 2, 3)
    ]
    task = persist_task(
        PROMPT, events, "<p>All three steps done.</p>", success=True,
        startTs=start_ms, endTs=start_ms + 240_000,
    )
    # Sub-agents: one over before the cut, one running at it, one started after it.
    early, late, later = (
        persist_task(
            "Review", (), f"part {n} reviewed", success=True, parent_task_id=task,
            startTs=start_ms + begin, endTs=start_ms + end,
        )
        for n, (begin, end) in enumerate(((10_000, 50_000), (70_000, 200_000), (100_000, 150_000)))
    )
    # One more that was over before the cut left the usage events of a run: a step counter
    # of a version that kept no totals, one with them, the totals of a fan-out it watched,
    # which are not its own, and the totals it closed with.  A side channel that ended ten
    # minutes later was charged to it: its row grew, and so did the task's, and then the
    # event that dates the charge was written.
    usage = (
        ("Steps: 2/100, Total tokens: 4,000, Budget: $0.20/$5.00, ", 0, ""),
        ("Steps: 3/100, Total tokens: 6,000, Budget: $0.30/$5.00, ", 3, "$0.3000"),
        ("Tokens: 5,215,925, Budget: $10.5066 (live, incl. parallel sub-agents),", 99, "$10.5066"),
        ("Steps: 5, Total tokens: 10,000, Budget: $0.5000, ", 5, "$0.5000"),
    )
    used = [
        {"type": "usage_info", "text": text, "ts": start_ms + 30_000 + 5_000 * n}
        | ({"total_steps": steps, "cost": cost} if cost else {})
        for n, (text, steps, cost) in enumerate(usage)
    ]
    charged = persist_task(
        "Review", used, "part 3 reviewed", success=True, parent_task_id=task,
        startTs=start_ms + 20_000, endTs=start_ms + 60_000,
    )
    updated, _running = persistence._add_late_task_usage(charged, 2_000, 0.75, 7)
    # Read while the row has grown and no event says so yet.
    between = task_digest.context(task, as_of_ms=start_ms + 300_000)
    sorcar_agent._append_late_usage_events(updated)
    charged_ms = int(time.time() * 1000)
    assert updated == [(one, 12_000, 1.25, 12) for one in (charged, task)]
    cut = start_ms + 90_000
    now, began, resumed = (
        time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ms / 1000))
        for ms in (cut, start_ms + 10_000, start_ms + 70_000)
    )
    past = task_digest.context(task, as_of_ms=cut)
    assert "Status: running" in past and "Ended:" not in past and f"Now: {now}" in past
    assert "Elapsed: 1 min 30 s" in past and "(0 min 30 s ago)" in past
    assert "step 1 done" in past and "step 2 done" not in past and "step 3 done" not in past
    assert "All three steps done" not in past and "== Sub-agent tasks (3) ==" in past
    assert f"[{early}] steps=5, cost=$0.50, started {began}, finished: part 0 reviewed" in past
    assert f"[{charged}] steps=5, cost=$0.50, started " in past  # as its row stood then
    assert f"[{late}] started {resumed}, running" in past
    assert later not in past and "part 1 reviewed" not in past
    assert task_digest.context(task, as_of_ms=start_ms - 1000).startswith(
        f"Error: task {task!r} had not started at "
    )
    # After the task's end, and at an instant that has not come: all of it.
    done = task_digest.context(task, as_of_ms=start_ms + 300_000)
    assert "Status: finished (<p>All three steps done.</p>)" in done and "step 3 done" in done
    assert f"[{late}] steps=5, cost=$0.50" in done and f"[{later}] steps=5" in done
    # Five minutes before the charge, whenever that instant is asked about: what a row held
    # is what its events dated by then state.
    assert f"[{charged}] steps=5, cost=$0.50" in done and between == done
    present = task_digest.context(task)
    future = task_digest.context(task, as_of_ms=int((time.time() + 3600) * 1000))
    assert "Status: finished" in present and future in (present, task_digest.context(task))
    # From the charge on its row is the one that grew; the other's never did.
    grown = f"[{charged}] steps=12, cost=$1.25"
    assert grown in present and grown in task_digest.context(task, as_of_ms=charged_ms)
    assert f"[{early}] steps=5, cost=$0.50" in present
