# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the ``/eta`` SEA, the finish-time predictor.

No mocks: the real registry and loader, the real task history and two
real agent runs against the scripted local model server.  What is pinned:

1. The script is the ``/eta`` command and a tool-less worker.
2. ``prompt`` names the task and the instant the question is asked
   at, a whole millisecond.
3. ``system_prompt`` and ``tools``: the SEA's own prompt, ``task_context`` alone.
4. ``task_context`` shows the task as it stood at that instant.
5. ``tool_call_hook`` ends the run with the corrected sentence, the
   agent's numbers echoed in it; numbers stated before the task was
   read are refused once a run; every other call is left alone.
6. ``corrected`` and ``calibrate``: the prior line without history,
   then the scored estimates of the tasks that had ended by then.
7. A task-info panel update (``run_task_update_sea``) is such a run,
   reminder included, and ``eta_observations.predictions`` reads its
   estimates back.

Every branch of ``eta_sea.py`` is reached.  The guard of ``corrected``
(a correction that is no estimate) is reached through the method
itself, with an estimate whose numbers are none (NaN): the time-left
reader hands the hook finite numbers only.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.eta import eta_sea
from kiss.agents.seas.eta.eta_sea import EtaSea
from kiss.agents.sorcar import eta_observations, sea_commands, time_left
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.eta_observations import (
    PREDICTOR_SCRIPT,
    PREDICTOR_SEA,
    TARGET,
    instant,
    target_text,
)
from kiss.agents.sorcar.persistence import _add_task, _get_db, _rw_lock
from kiss.agents.sorcar.time_left import TimeLeft
from kiss.core.brand import render_brand
from kiss.core.tool_verdict import ALLOW, refuse
from kiss.server.task_update import run_task_update_sea
from kiss.tests.agents.seas.conftest import persist_task
from kiss.tests.agents.seas.sea_contract import assert_worker_contract
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve, tool_call_body

# Every test starts with an empty SEA registry and an empty task history
# (conftest ``reset_registry`` / ``empty_history``): the correction reads
# every estimate the history holds.
pytestmark = pytest.mark.usefixtures("reset_registry", "empty_history")

_NO_TASK = "0123456789abcdef0123456789abcdef"
"""A task id no history row has."""

_ANSWER = "<p>Half done. Time left: 5-10 min, most likely 7 min.</p>"
_CONTENT = "<p>Half done.</p>"
_AGENT = TimeLeft(300.0, 420.0, 600.0)
"""What the agent answers, that answer without its sentence, and the estimate it states."""


def _ms(seconds: float) -> int:
    """Return the epoch *seconds* in milliseconds, as a row's ``startTs`` / ``endTs`` hold them."""
    return int(seconds * 1000)


def _prior(best_s: float) -> TimeLeft:
    """Return what the prior line makes of an agent's most likely *best_s* seconds."""
    best = math.exp(eta_sea.PRIOR_INTERCEPT + eta_sea.PRIOR_SLOPE * math.log(best_s))
    return TimeLeft(best * math.exp(eta_sea.PRIOR_LOW), best, best * math.exp(eta_sea.PRIOR_HIGH))


def _running_task(started_at: float) -> str:
    """Persist a task that started at *started_at* (epoch seconds) and still runs; return its id."""
    return persist_task("Build the compiler", (), None, startTs=_ms(started_at), endTs=0)


def _finished_task_with_estimate(now: float) -> None:
    """Persist a task that ended 30 minutes before *now* and the estimate it got an hour before.

    The estimate (:data:`_ANSWER`), answered within ten seconds, said 7 minutes when the
    task had 30 minutes left.
    """
    done = persist_task(
        "Fix the lexer", (), "<p>Fixed.</p>", success=True,
        startTs=_ms(now - 7200), endTs=_ms(now - 1800),
    )
    persist_task(
        EtaSea().prompt(target_text(done, now - 3600)), (), _ANSWER, success=True,
        sea=PREDICTOR_SEA, subagent={"parent_task_id": done, "side_channel": True},
        startTs=_ms(now - 3600), endTs=_ms(now - 3590),
    )


def _scored(
    now: float, factors: tuple[float, ...], age_days: float = 0.05, copies: int = 200,
    sea: str = "", elapsed_s: float = 60.0, children: tuple[int, int] = (0, 0),
) -> list[dict[str, Any]]:
    """Return scored estimates whose real time left was each of *factors* times the agent's.

    The agent said 5, 10 and 20 minutes; every (size, factor) pair is
    there *copies* times, its task ran the SEA *sea*, had run
    *elapsed_s* seconds when asked, had started the first and still
    ran the second number of *children*, and ended *age_days* days
    before *now*.
    """
    ended_at = now - age_days * 86400.0
    return [
        {"best_s": size, "actual_s": size * factor, "ended_at": ended_at, "sea": sea,
         "elapsed_s": elapsed_s, "children": children[0], "children_running": children[1]}
        for size in (300.0, 600.0, 1200.0)
        for factor in factors
    ] * copies


def test_eta_is_a_registered_tool_less_worker() -> None:
    """``/eta`` is the predictor's script: it loads, passes the daemon's check, locks its tools."""
    assert sea_commands.get_command("eta") == PREDICTOR_SCRIPT == Path(eta_sea.__file__).resolve()
    assert PREDICTOR_SCRIPT.stem == PREDICTOR_SEA
    loaded = sea_commands.load_sea(PREDICTOR_SCRIPT)
    assert type(loaded).__name__ == "EtaSea" and loaded.path == PREDICTOR_SCRIPT
    check = sea_commands.check_sea(PREDICTOR_SCRIPT)
    assert "/eta" in check.description and [t.__name__ for t in check.tools] == ["task_context"]
    own = {"tool_profile": "none", "locked": ["tool_profile"]}
    assert_worker_contract(eta_sea, EtaSea(), own)
    assert EtaSea().settings({"tool_profile": "shell"}) == own


def test_prompt_names_the_task_and_the_instant_it_is_asked_at() -> None:
    """A named target is kept, a bare id is dated now, and asking the prompt again changes nothing.

    An instant is written to the millisecond; "now" is the first whole millisecond that is
    not before the call.  Without an id the target is the calling task: the daemon fills
    its id in for the ``{task_id}`` the prompt holds.
    """
    sea = EtaSea()
    named = sea.prompt(f"how long? {_NO_TASK} as of 1700000000.25")
    target = f"{_NO_TASK} as of 1700000000.250"
    assert named == eta_sea.QUESTION + "\n\n" + eta_sea.ADD_TO_PROMPT.format(target=target)
    assert sea.as_of == 1700000000.25
    assert sea.prompt(named) == named and sea.as_of == 1700000000.25
    # A whole second is written like every other instant.
    assert f"{_NO_TASK} as of 1700000000.000:" in sea.prompt(f"{_NO_TASK} as of 1700000000")

    assert (instant(1700000000.25), instant(1700000000.2501)) == (1700000000.25, 1700000000.251)
    for task, holder in ((f"/eta {_NO_TASK}", _NO_TASK), ("", "{task_id}")):
        before = time.time()
        asked = sea.prompt(task)
        now = sea.as_of
        assert instant(before) <= now <= instant(time.time()), task
        dated = TARGET.search(asked)
        assert dated is not None and dated[0] == target_text(holder, now), task
        assert float(dated[2]) == now, task
        time.sleep(0.002)  # asked again at a later instant, the prompt keeps the one it names
        assert sea.prompt(asked) == asked and sea.as_of == now, task

    run = sea_commands.evaluate_sea([EtaSea()], "", _NO_TASK)
    filled = TARGET.search(run.prompt)
    assert filled is not None and filled[1] == _NO_TASK and "{task_id}" not in run.prompt


def test_prompt_keeps_an_instant_named_more_finely_than_the_millisecond() -> None:
    """An instant with more than three decimals is asked about in its millisecond.

    Not in its whole second (``time.time()`` as it prints would show the task as it stood
    up to a second earlier), and never in the next millisecond, which would show what
    happened after the instant.
    """
    sea = EtaSea()
    for finer in ("1700000000.2504", "1700000000.2509"):
        asked = sea.prompt(f"{_NO_TASK} as of {finer}")
        assert sea.as_of == 1700000000.25 and target_text(_NO_TASK, sea.as_of) in asked


def test_system_prompt_is_the_seas_own_whatever_was_assembled() -> None:
    """``system_prompt`` replaces the assembled prompt by the brand-filled recipe of two tools."""
    text = EtaSea().system_prompt("ASSEMBLED PROMPT")
    assert text == render_brand(eta_sea.SYSTEM_PROMPT) == EtaSea().system_prompt("")
    assert "ASSEMBLED PROMPT" not in text and "{{" not in text
    assert "`task_context`" in text and "`finish`" in text


def test_tools_is_task_context_alone_and_forgets_the_task_of_an_earlier_run() -> None:
    """``tools`` adds the one tool and starts a run: no task read yet, no reminder given."""
    sea = EtaSea()
    assert sea.tool_call_hook("finish", {"summary_in_html": _ANSWER}) == refuse(eta_sea.READ_FIRST)
    sea.task_context(_NO_TASK)
    assert (sea.task_id, sea.reminded) == (_NO_TASK, True)
    assert sea.tools([]) == [sea.task_context] and (sea.task_id, sea.reminded) == ("", False)


def test_task_context_shows_the_task_as_it_stood_at_the_asked_instant() -> None:
    """A question sees what had happened by its millisecond, and a task still running then.

    Of two events a millisecond apart, the one dated at the asked instant is there and the
    next one is not; a question asked in the task's first millisecond sees the task.
    """
    start_ms = _ms(time.time() - 600)
    asked_ms = start_ms + 120_500
    events = [
        {"type": "tool_call", "name": "Bash", "command": "make lexer", "ts": asked_ms},
        {"type": "tool_call", "name": "Bash", "command": "make parser", "ts": asked_ms + 1},
    ]
    task_id = persist_task(
        "Build the compiler", events, "<p>Compiler built.</p>", success=True,
        startTs=start_ms, endTs=start_ms + 400_000,
    )
    sea = EtaSea()
    sea.prompt(target_text(task_id, asked_ms / 1000))
    then = sea.task_context(f" {task_id} ")
    assert sea.task_id == task_id
    assert "make lexer" in then and "Status: running" in then
    assert "make parser" not in then and "Compiler built" not in then
    sea.prompt(target_text(task_id, start_ms / 1000))
    started = sea.task_context(task_id)
    assert "Status: running" in started and "make lexer" not in started
    # Asked now, the same task shows how it went on and how it ended.
    now = EtaSea().task_context(task_id)
    assert "make parser" in now and "Compiler built" in now and "Status: running" not in now
    assert EtaSea().task_context(_NO_TASK) == f"Error: no task with id {_NO_TASK!r}."


def test_tool_call_hook_ends_the_run_with_the_corrected_sentence() -> None:
    """Only a ``finish`` that states numbers about a task the run has read is rewritten.

    The numbers become the ones ``corrected`` makes of them for the
    instant the prompt names, here one at which the lexer task had not
    ended: its outcome, known by now, must not count.
    """
    now = time.time()
    _finished_task_with_estimate(now)
    task_id = _running_task(now - 3000)
    sea = EtaSea()
    sea.prompt(target_text(task_id, now - 2000))
    sea.tools([])
    sea.task_context(task_id)
    assert sea.tool_call_hook("task_context", {"task_id": task_id}) == ALLOW
    for answer in ("", _CONTENT, "<p>Waiting for the user. Time left: unknown.</p>"):
        assert sea.tool_call_hook("finish", {"summary_in_html": answer}) == ALLOW, answer

    verdict = sea.tool_call_hook("finish", {"summary_in_html": _ANSWER, "success": False})
    assert verdict.ends_run and not verdict.allowed and verdict.success is False
    # ``success`` is read as ``finish`` itself reads it: a model may send it as a string.
    said_no = sea.tool_call_hook("finish", {"summary_in_html": _ANSWER, "success": "false"})
    assert said_no.ends_run and said_no.success is False
    assert "(uncorrected estimate 5-10 min, most likely 7 min)" in verdict.text
    read = time_left.split(verdict.text)
    assert read.content == time_left.split(_ANSWER).content == _CONTENT and read.agent == _AGENT
    corrected = sea.corrected(task_id, sea.as_of, _AGENT)
    learned = sea.corrected(task_id, now, _AGENT)
    assert corrected != _AGENT and corrected.best < learned.best - 10
    # The sentence states tenths of a minute: what is read back is within 3 s.
    assert read.estimate == pytest.approx(tuple(corrected), abs=3.0)
    # Under a minute (where the correction of six seconds stays) it states hundredths: 0.3 s.
    soon = "<p>Done. Time left: 0-0.2 min, most likely 0.1 min.</p>"
    shortly = sea.corrected(task_id, sea.as_of, TimeLeft(0.0, 6.0, 12.0))
    stated = time_left.split(sea.tool_call_hook("finish", {"summary_in_html": soon}).text)
    assert shortly.high < 60.0 and stated.estimate == pytest.approx(tuple(shortly), abs=0.3)

    # A run whose prompt named no instant is corrected as of now; its plain-text answer is
    # corrected as the HTML it renders to, and it succeeds unless the agent said otherwise.
    undated = EtaSea()
    undated.task_context(task_id)
    plain = undated.tool_call_hook("finish", {"summary_in_html": _ANSWER[3:-4]})
    assert plain.ends_run and plain.success is True and plain.text.startswith("<p>Half done. ")
    assert time_left.split(plain.text).estimate == pytest.approx(tuple(learned), abs=3.0)


def test_tool_call_hook_refuses_numbers_about_an_unread_task_once_a_run() -> None:
    """Numbers stated before any ``task_context`` call are refused once, and nothing else is.

    An agent that insists is left its answer as it is; ``tools`` starts the next run, whose
    agent is reminded again and, once it has read the task, corrected.
    """
    task_id = _running_task(time.time() - 3000)
    sea = EtaSea()
    sea.tools([])
    numbers = {"summary_in_html": _ANSWER}
    # Nothing to correct, so nothing to read first: no reminder, and none used up.
    for answer in ("", _CONTENT, "<p>Waiting for the user. Time left: unknown.</p>"):
        assert sea.tool_call_hook("finish", {"summary_in_html": answer}) == ALLOW, answer
    assert sea.tool_call_hook("finish", numbers) == refuse(eta_sea.READ_FIRST)
    assert sea.tool_call_hook("finish", numbers) == ALLOW

    sea.tools([])
    assert sea.tool_call_hook("finish", numbers) == refuse(eta_sea.READ_FIRST)
    sea.task_context(task_id)
    read = sea.tool_call_hook("finish", numbers)
    assert read.ends_run and "(uncorrected estimate 5-10 min, most likely 7 min)" in read.text


def test_corrected_learns_from_the_tasks_that_had_ended_by_the_asked_instant() -> None:
    """Unknown task: the agent's estimate.  No history: the prior.  Then finished tasks count."""
    sea, now = EtaSea(), time.time()
    assert sea.corrected(_NO_TASK, now, _AGENT) is _AGENT
    task_id = _running_task(now - 3000)
    prior = _prior(420.0)
    assert sea.corrected(task_id, now, _AGENT) == pytest.approx(prior)

    # One task that had 30 minutes left where 7 were estimated moves the most likely value
    # towards 30 minutes by its share: the prior counts as PRIOR_WEIGHT such tasks.
    _finished_task_with_estimate(now)
    moved = prior.best * (1800.0 / prior.best) ** (1 / (1 + eta_sea.PRIOR_WEIGHT))
    assert sea.corrected(task_id, now, _AGENT).best == pytest.approx(moved, rel=0.01)
    # An estimate asked before that task ended cannot know how it went.
    assert sea.corrected(task_id, now - 2000, _AGENT) == pytest.approx(prior)
    # A correction that is no estimate (here: of numbers that are none) is not used.
    nothing = TimeLeft(math.nan, math.nan, math.nan)
    assert sea.corrected(task_id, now, nothing) is nothing


def test_calibrate_follows_the_scored_estimates_and_forgets_old_ones() -> None:
    """No history: the prior line.  Recent history: its line and its spread.  Old: nothing."""
    sea, now = EtaSea(), 1_800_000_000.0
    known = {"best_s": 600.0, "asked_at": now, "sea": "", "elapsed_s": 60.0,
             "children": 0, "children_running": 0}
    assert sea.calibrate(known, []) == pytest.approx(_prior(600.0))

    # 1800 estimates whose real time left was 3 times the agent's, give or take a factor of 2:
    # the most likely value triples, and the range runs from half of it to twice it.
    tripling = _scored(now, (1.5, 3.0, 6.0))
    tripled = sea.calibrate(known, tripling)
    assert tripled.best == pytest.approx(3 * 600.0, rel=0.05)
    assert tripled.low == pytest.approx(tripled.best / 2, rel=0.1)
    assert tripled.high == pytest.approx(tripled.best * 2, rel=0.1)

    # The same estimates 20 half-lives old: the prior again, and nothing next to 90 recent ones.
    old = _scored(now, (1.5, 3.0, 6.0), age_days=20 * eta_sea.HALF_LIFE_DAYS)
    assert sea.calibrate(known, old) == pytest.approx(_prior(600.0), rel=1e-3)
    exact = _scored(now, (1.0,), copies=30)
    assert sea.calibrate(known, exact).best == pytest.approx(600.0, rel=0.05)
    assert sea.calibrate(known, old + exact) == pytest.approx(sea.calibrate(known, exact), rel=1e-3)

    # A few tasks that ended far sooner (later) than the rest pull the line down (up), but not
    # the most likely value: it is where the middle one of the real finishes lay.
    sooner = _scored(now, (3.0,) * 19 + (0.03,), copies=10)
    later = _scored(now, (3.0,) * 19 + (300.0,), copies=10)
    assert sea.calibrate(known, sooner).best == pytest.approx(3 * 600.0, rel=0.05)
    assert sea.calibrate(known, later).best == pytest.approx(3 * 600.0, rel=0.05)

    # Tasks of another kind (they run another SEA) that ended 10 times sooner than estimated
    # leave a plain task's estimate alone, and an estimate of their kind follows them.  A kind
    # without a scored estimate starts from those of every kind: its range holds both.
    mixed = tripling + _scored(now, (0.1,), copies=100, sea="sync_sea")
    plain = sea.calibrate(known, mixed)
    assert plain.best == pytest.approx(3 * 600.0, rel=0.05)
    assert plain.low == pytest.approx(plain.best / 2, rel=0.1)
    assert sea.calibrate(known | {"sea": "sync_sea"}, mixed).best == pytest.approx(60.0, rel=0.1)
    unseen = sea.calibrate(known | {"sea": "paper_sea"}, mixed)
    assert unseen.best == pytest.approx(3 * 600.0, rel=0.05)
    assert unseen.low == pytest.approx(60.0, rel=0.1)
    assert unseen.high == pytest.approx(unseen.best * 2, rel=0.1)

    # The agent's one-minute and 60-hour estimates were exact and its one-hour ones 4 times too
    # low: no line says so, the scored estimates of about the same size do.
    turned_out = ((60.0, 1.0), (3600.0, 4.0), (216000.0, 1.0))
    bent = [
        {"best_s": size, "actual_s": size * factor, "ended_at": now - 3600.0, "sea": "",
         "elapsed_s": 60.0, "children": 0, "children_running": 0}
        for size, factor in turned_out
    ] * 300
    for size, factor in turned_out:
        made = sea.calibrate(known | {"best_s": size}, bent)
        assert made.best == pytest.approx(size * factor, rel=0.05), size

    # A minute into a run the agent's estimates were exact, three hours into one 4 times too
    # low: an estimate is corrected by the ones made as far into a run.
    staged = _scored(now, (1.0,)) + _scored(now, (4.0,), elapsed_s=10800.0)
    assert sea.calibrate(known, staged).best == pytest.approx(600.0, rel=0.05)
    hours_in = sea.calibrate(known | {"elapsed_s": 10800.0}, staged)
    assert hours_in.best == pytest.approx(4 * 600.0, rel=0.05)

    # With two of three sub-agents still running the agent's estimates were exact, with all
    # three finished 4 times too high: an estimate follows the ones made in the same phase.
    phased = _scored(now, (1.0,), children=(3, 2)) + _scored(now, (0.25,), children=(3, 0))
    running = sea.calibrate(known | {"children": 3, "children_running": 2}, phased)
    assert running.best == pytest.approx(600.0, rel=0.05)
    closing = sea.calibrate(known | {"children": 3, "children_running": 0}, phased)
    assert closing.best == pytest.approx(600.0 / 4, rel=0.05)

    # The agent's 10-minute estimates were exact and its 40-minute ones 10 times off, either
    # way: the range is read off nearer estimates than the most likely value is, so that of a
    # 10-minute estimate stays narrow where the 40-minute ones would already count for it.
    uneven = [
        {"best_s": size, "actual_s": size * factor, "ended_at": now - 3600.0, "sea": "",
         "elapsed_s": 60.0, "children": 0, "children_running": 0}
        for size, factor in ((600.0, 1.0), (600.0, 1.0), (2400.0, 0.1), (2400.0, 10.0))
    ] * 300
    narrow = sea.calibrate(known, uneven)
    assert narrow.low == pytest.approx(600.0, rel=0.05)
    assert narrow.high == pytest.approx(600.0, rel=0.05)
    wide = sea.calibrate(known | {"best_s": 2400.0}, uneven)
    assert wide.best == pytest.approx(2400.0, rel=0.05)
    assert wide.low == pytest.approx(240.0, rel=0.05)
    assert wide.high == pytest.approx(24000.0, rel=0.05)

    # The range always holds its most likely value, also where a year caps them (an agent's
    # 30 and 400 days).
    histories: list[list[dict[str, Any]]] = [
        [], tripling, old, sooner, later, mixed, bent, staged, phased, uneven,
    ]
    for best_s in (0.0, 600.0, 30 * 86400.0, 400 * 86400.0):
        for past in histories:
            made = sea.calibrate(known | {"best_s": best_s}, past)
            assert 0 < made.low <= made.best <= made.high <= eta_sea._YEAR_S, (best_s, made)


def _estimate_rows(task_id: str) -> list[dict[str, Any]]:
    """Return the history rows of the runs that were started about *task_id*, oldest first."""
    with _rw_lock.read_lock():
        rows = _get_db().execute(
            "SELECT id, task, sea, is_side_channel, result FROM task_history "
            "WHERE parent_task_id = ? ORDER BY timestamp ASC, rowid ASC",
            (task_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def test_a_panel_update_is_an_eta_run_whose_estimate_is_corrected_and_kept(tmp_path: Path) -> None:
    """The panel's update runs the SEA: two model calls, the corrected answer, a row to score.

    The parent is as the task runner leaves it mid-run (a persisted row in a chat, exposed
    through ``last_task_id``); the child inherits its model, the scripted local one.  The
    history holds no finished task, so the correction is the prior's.  The agent of a
    second update states its numbers before it has read the task: it is sent to read it
    (a third model call), and its answer is corrected like the first one's.
    """
    parent = ChatSorcarAgent("eta-parent")
    parent.work_dir = str(tmp_path)
    task_id, chat_id = _add_task(
        "Parent task prompt", chat_id="", extra={"model": MODEL, "work_dir": str(tmp_path)},
    )
    parent.resume_chat_by_id(chat_id)
    with parent._task_id_lock:
        parent._last_task_id = task_id
    read_task = tool_call_body("task_context", {"task_id": task_id}, prompt_tokens=500)
    script = [
        read_task, finish_body(_ANSWER, prompt_tokens=800),
        finish_body(_ANSWER, prompt_tokens=400), read_task, finish_body(_ANSWER, prompt_tokens=900),
    ]
    asked_at = instant(time.time())
    with serve(script) as (url, requests):
        parent.model_name = MODEL
        parent.model_config = {"base_url": url, "api_key": "local"}
        text, _cost = run_task_update_sea(parent, task_id, asked_at)
        between = instant(time.time())
        reminded, _cost = run_task_update_sea(parent, task_id)
    ended = instant(time.time())

    calls = [request for request in requests if request.get("tools")]
    assert len(calls) == 2 + 3
    assert text.endswith("(uncorrected estimate 5-10 min, most likely 7 min).</p>")
    read = time_left.split(text)
    assert read.content == _CONTENT and read.agent == _AGENT
    assert read.estimate == pytest.approx(tuple(_prior(420.0)), abs=3.0)
    # The second agent read the reminder as the result of its refused ``finish``.
    refused = [message for message in calls[3]["messages"] if message["role"] == "tool"]
    assert len(refused) == 1 and eta_sea.READ_FIRST in str(refused[0]["content"])
    assert reminded == text

    rows = _estimate_rows(task_id)
    assert PREDICTOR_SEA == "eta_sea"
    assert [(row["sea"], row["is_side_channel"]) for row in rows] == [(PREDICTOR_SEA, 1)] * 2
    # Each row keeps the corrected answer and is read back as an estimate to score: the task
    # and the instant its prompt names (the caller's, else "now"), the agent's numbers and
    # the corrected ones shown.
    first, second = eta_observations.predictions()
    for row, one in zip(rows, (first, second), strict=True):
        assert row["result"] == text
        assert target_text(task_id, one["asked_at"]) in row["task"]
        assert (one["id"], one["task_id"], one["actual_s"]) == (row["id"], task_id, 0.0)
        assert (one["low_s"], one["best_s"], one["high_s"]) == _AGENT
        assert (one["shown_low_s"], one["shown_best_s"], one["shown_high_s"]) == read.estimate
    assert asked_at == first["asked_at"] <= first["answered_at"] <= between
    assert between <= second["asked_at"] <= second["answered_at"] <= ended
    # The second estimate was asked when the first had been answered: it knew of it.
    assert (first["update_index"], first["prev_best_s"], first["prev_asked_at"]) == (0, 0.0, 0.0)
    assert (second["update_index"], second["prev_best_s"], second["prev_asked_at"]) == (
        1, _AGENT.best, asked_at,
    )
