# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the finish-time predictor said, and how each task really ended.

The ``/eta`` SEA (:mod:`kiss.agents.seas.eta.eta_sea`) estimates the
time a running task has left.  Every estimate is a row of the task
history (the answer of a side-channel run about the task), and so is
the task itself, whose row records when it ended.  Joined, the two are
an *observation*: what was estimated, what was known at that moment,
and the time the task really had left.  Nothing else is stored for
them, so the record cannot drift from the history it is read from, and
every estimate made before this module existed counts too.

The SEA corrects each new estimate with the observations of the tasks
that had finished by then (:func:`history`).  Each task that ends
successfully after an estimate of its time left adds to them, which
is how the predictor gets more precise task by task; the judge
(:mod:`kiss.agents.sorcar.eta_judge`) scores the SEA on them.

An observation is a dict.  What was known when the estimate was made
(:func:`query` returns these keys for an estimate about to be made):

``task_id``            the task the estimate is about
``asked_at``           when the estimate was asked for (epoch seconds, a
                       whole millisecond like every instant here)
``elapsed_s``          how long the task had run by then
``low_s`` ``best_s`` ``high_s``
                       the answering agent's own estimate of the time
                       left (earliest, most likely, latest), in seconds
``update_index``       how many estimates of the task had been answered
                       before then
``prev_best_s`` ``prev_asked_at``
                       the agent's ``best_s`` in the last of them and
                       when it was asked (both 0 without one)
``is_subagent``        whether the task is another task's sub-agent
``is_cron``            whether the scheduler, an agent or another program
                       started the task rather than a user, or the task
                       is a sub-task of such a run
``sea``                the SEA the task runs (``""``: plain Sorcar)
``prompt_chars``       the length of the task's prompt
``machine``            the short host name of the machine the task runs
                       on (``""``: the machine of this history)
``children``           sub-agents the task had started by then
``children_running``   how many of them were still running

and how it turned out (:func:`predictions` adds these):

``id``                 the estimate's own history row
``answered_at``        when its answer was there: its run's end (epoch
                       seconds)
``model``              the model that answered
``cost``               what the estimate cost (USD)
``shown_low_s`` ``shown_best_s`` ``shown_high_s``
                       the estimate the user was shown
``ended_at``           when the task ended (0 while it runs)
``success``            whether the task ended successfully
``actual_s``           the time the task really had left (0 while it runs)

A task's final step count and spend are deliberately no keys: they
were not known when the estimate was made.  Neither is the task's
model (its row holds the last one the task switched to) nor, before
the outcome, the answering model (a run cannot name its own model
when it corrects its estimate).
"""

from __future__ import annotations

import contextvars
import functools
import json
import re
import threading
import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from operator import itemgetter
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import persistence, time_left
from kiss.agents.sorcar.chat_summary import end_ms, launch_ms
from kiss.agents.sorcar.sea_files import installed_sea
from kiss.agents.sorcar.time_left import TimeLeft
from kiss.core.locked import locked_call
from kiss.core.tool_interrupt import call_without_injection

PREDICTOR_SEA = "eta_sea"
"""The ``sea`` column of an estimate's history row: the stem of the SEA's script."""

PREDICTOR_SCRIPT = installed_sea(
    Path(__file__).resolve().parent.parent / "seas" / "eta" / "eta_sea.py"
)
"""The SEA's script: the file the panel runs and the judge measures (the source, or its
bytecode where the installation has no source)."""

LEGACY_QUESTION = "What has this task done so far"
"""How the prompt of an estimate begins that the ``/ask`` agent answered, before the SEA existed."""

LEGACY_WIDENING = 1.75
"""The factor a legacy estimate's range was widened by before it was shown (low / f, high * f)."""

HISTORY_DAYS = 90.0
"""How far back :func:`predictions` reads by default: older estimates say little about today's."""

TARGET = re.compile(r"(\{task_id\}|\b[0-9a-f]{32}) as of ([0-9]{9,11}(?:\.[0-9]+)?)\b")
"""What an estimate's prompt names: the task and the instant it is asked at.

The task is its id, or the ``{task_id}`` a prompt holds until the daemon fills in the
calling task's.  The instant is in epoch seconds; :func:`target_text` writes it to the
millisecond and :func:`millisecond` reads it.
"""

QUERY_KEYS = (
    "task_id", "asked_at", "elapsed_s", "low_s", "best_s", "high_s", "update_index",
    "prev_best_s", "prev_asked_at", "is_subagent", "is_cron", "sea", "prompt_chars",
    "children", "children_running", "machine",
)
"""The keys of an observation that were known when its estimate was made (:func:`query`'s)."""

_ID_CHUNK = 500
"""Task ids per SQL statement (under SQLite's limit of bound values)."""

_PREDICTOR_COLUMNS = (
    "id", "timestamp", "end_ts", "parent_task_id", "task", "result", "model", "sea", "cost",
)
_PREDICTOR_WHERE = "is_side_channel = 1 AND timestamp >= ? AND "
_TASK_COLUMNS = (
    "id", "timestamp", "start_ts", "end_ts", "success", "sea", "is_cron", "parent_task_id",
    "machine", "length(task)",
)
_CHILD_COLUMNS = ("parent_task_id", "timestamp", "start_ts", "end_ts")

_reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eta-history")
"""The thread of :func:`reading`: one, which keeps its connection to the history."""

_waiting: dict[tuple[object, ...], Future[list[dict[str, Any]]]] = {}
"""The reads :data:`_reader` has not begun yet, by the history and the rows they read."""

_waiting_lock = threading.RLock()


def instant(at: float) -> float:
    """Return the instant an estimate asked at *at* names: epoch seconds, to the millisecond.

    The first whole millisecond that is not before *at*, the unit the
    task history dates its events in: all that had happened by *at*
    had happened by then (a task that has just started has started).
    Worked out in whole numbers, since ``at * 1000`` rounds: the
    result is never below *at*, and an instant is returned as it is.
    """
    numerator, denominator = at.as_integer_ratio()
    index = -(-numerator * 1000 // denominator)  # the first millisecond not before *at*
    earlier = (index - 1) / 1000.0  # the float of the one before it may be *at* itself
    return earlier if earlier >= at else index / 1000.0


def millisecond(text: str) -> float:
    """Return the instant the decimal number of epoch seconds *text* lies in.

    The number cut to its millisecond, never rounded to the next one:
    nothing dated after a named instant is ever shown for it.  *text*
    is the instant a prompt names (:data:`TARGET`) or the ``repr`` of a
    clock reading, which is the shortest text that reads back as it.
    """
    seconds, _, fraction = text.partition(".")
    return int(seconds + fraction[:3].ljust(3, "0")) / 1000.0


def target_text(task_id: str, as_of: float) -> str:
    """Return how an estimate's prompt names its target, as :data:`TARGET` reads it.

    Args:
        task_id: The task the estimate is about.
        as_of: The instant the estimate is asked at (:func:`instant`).
    """
    return f"{task_id} as of {as_of:.3f}"


def _select(columns: tuple[str, ...], where: str, params: Iterable[object]) -> list[dict[str, Any]]:
    """Return the *columns* of the task history's rows that *where* keeps, read under its read lock.

    SQLite packs all of them into one row, a JSON text.  ``sqlite3``
    lets go of the interpreter lock for every row it fetches, and
    waits up to a switch interval (5 ms) to get it back from a thread
    that computes: the 10,000 estimates of a busy history took half a
    second to read row by row alone, and two minutes next to one such
    thread of the daemon.
    """
    db = persistence._get_db()
    with persistence._rw_lock.read_lock():
        (packed,) = db.execute(
            f"SELECT json_group_array(json_array({', '.join(columns)})) "
            f"FROM task_history WHERE {where}",
            tuple(params),
        ).fetchone()
    return [dict(zip(columns, row, strict=True)) for row in json.loads(packed)]


def _select_by_ids(
    columns: tuple[str, ...], where: str, ids: list[str],
    own: persistence._RowFilter = persistence._EVERY_ROW,
) -> list[dict[str, Any]]:
    """Return the *columns* of the rows of *where* (which ends with ``IN``) for *ids* *own* keeps.

    A chunk of the ids per statement.
    """
    rows: list[dict[str, Any]] = []
    for start in range(0, len(ids), _ID_CHUNK):
        chunk = ids[start:start + _ID_CHUNK]
        marks = ",".join("?" * len(chunk))
        rows += _select(columns, f"{where} ({marks}) {own[0]}", [*chunk, *own[1]])
    return rows


def _predictor_rows(since: float, own: persistence._RowFilter) -> list[dict[str, Any]]:
    """Return the history rows *own* keeps of the estimates asked since *since* (epoch seconds).

    Only the runs the task-info panel started (side-channel rows): the
    SEA's own carry its name; the ones the ``/ask`` agent answered
    before are found by their prompt, which the SEA's begins with too
    (the ``task`` index serves the prefix range).
    """
    after = LEGACY_QUESTION[:-1] + chr(ord(LEGACY_QUESTION[-1]) + 1)
    return _select(
        _PREDICTOR_COLUMNS, _PREDICTOR_WHERE + f"sea = ? {own[0]}",
        (since, PREDICTOR_SEA, *own[1]),
    ) + _select(
        _PREDICTOR_COLUMNS,
        _PREDICTOR_WHERE + f"task >= ? AND task < ? AND sea IS NOT ? {own[0]}",
        (since, LEGACY_QUESTION, after, PREDICTOR_SEA, *own[1]),
    )


def _child_spans(
    task_ids: list[str], own: persistence._RowFilter = persistence._EVERY_ROW,
) -> dict[str, list[tuple[int, int]]]:
    """Return per task the ``(start, end)`` of its sub-agents (epoch ms; end 0 while running).

    Of the sub-agents' rows that *own* keeps.
    """
    spans: dict[str, list[tuple[int, int]]] = {}
    where = "is_side_channel = 0 AND parent_task_id IN"
    for row in _select_by_ids(_CHILD_COLUMNS, where, task_ids, own):
        start = launch_ms(row["start_ts"], row["timestamp"])
        spans.setdefault(row["parent_task_id"], []).append((start, end_ms(row["end_ts"])))
    return spans


def known_at(one: dict[str, Any]) -> float:
    """Return when the outcome of the scored observation *one* was known (epoch seconds).

    Its task had ended and its own answer was there: an estimate
    still being answered when its task ended was no scored estimate
    yet.
    """
    return float(max(one["ended_at"], one["answered_at"]))


def _earlier(estimates: list[dict[str, Any]], asked_at: float) -> list[dict[str, Any]]:
    """Return those of a task's *estimates*, oldest first, that were answered before *asked_at*.

    An estimate asked while another one of its task was still being
    answered did not know that one, whichever was asked first; nor
    one answered in the millisecond it was asked in.  No estimate is
    answered before it is asked, so the ones asked up to *asked_at*
    hold them all: reading a task's estimates in the order they were
    asked (:func:`predictions`) and reading all of them later
    (:func:`query`) find the same ones.
    """
    return [one for one in estimates if one["answered_at"] < asked_at]


def _features(
    task: dict[str, Any],
    children: list[tuple[int, int]],
    asked_at: float,
    agent: TimeLeft,
    earlier: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return what was known when *agent*, an estimate of *task*, was made at *asked_at*.

    Args:
        task: The task's history row (:data:`_TASK_COLUMNS`).
        children: The spans of its sub-agents (:func:`_child_spans`).
        asked_at: When the estimate was asked for (epoch seconds).
        agent: The answering agent's own estimate.
        earlier: The task's estimates that had been answered before
            then (:func:`_earlier`).
    """
    asked_ms = round(asked_at * 1000)
    previous = earlier[-1] if earlier else {"best_s": 0.0, "asked_at": 0.0}
    return {
        "task_id": task["id"],
        "asked_at": asked_at,
        "elapsed_s": max(asked_at - launch_ms(task["start_ts"], task["timestamp"]) / 1000.0, 0.0),
        "low_s": agent.low,
        "best_s": agent.best,
        "high_s": agent.high,
        "update_index": len(earlier),
        "prev_best_s": previous["best_s"],
        "prev_asked_at": previous["asked_at"],
        "is_subagent": bool(task["parent_task_id"]),
        "is_cron": bool(task["is_cron"]),
        "sea": task["sea"] or "",
        "prompt_chars": int(task["length(task)"] or 0),
        "children": sum(1 for start, _end in children if start <= asked_ms),
        "children_running": sum(
            1 for start, end in children if start <= asked_ms and not 0 < end <= asked_ms
        ),
        "machine": task["machine"] or "",
    }


@functools.lru_cache(maxsize=1 << 14)
def _read(answer: str) -> time_left.Split:
    """Return :func:`time_left.split` of *answer*, remembered.

    Every update reads all the answers of the last days again, and an
    ended answer never changes: remembering them saves the most of the
    time :func:`predictions` takes.
    """
    return time_left.split(answer)


def predictions(
    days: float = HISTORY_DAYS, own: persistence._RowFilter = persistence._EVERY_ROW,
) -> list[dict[str, Any]]:
    """Return every estimate of the last *days* days that states numbers, oldest first.

    Each is an observation (see the module docstring): what was known
    when it was made and, once its task has ended, how it turned out.
    An estimate is about the task its prompt names (:data:`TARGET`),
    asked at the instant named there; one that names none (the ``/ask``
    agent's) is about the task it ran under, asked in the millisecond
    its row was created in (:func:`millisecond`).  It is one once its
    run has ended: a row without an end has no answer to count yet.
    The agent's own numbers are the ones its answer echoes in
    brackets, else the sentence's (an answer nobody corrected); the
    numbers shown are the sentence's, a legacy one's range widened as
    it was shown (:data:`LEGACY_WIDENING`).

    Args:
        days: How far back to read.
        own: Only the rows this filter keeps (``kiss.server.access.own_rows_sql``):
            the estimates recorded for one user, of that user's tasks
            and their sub-agents.  How long somebody's tasks took is
            theirs, so the estimates shown to a user are corrected
            with that user's past and nobody else's.
    """
    asked: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    for row in _predictor_rows(time.time() - days * 86400.0, own):
        named = TARGET.search(row["task"] or "")
        task_id = named[1] if named else row["parent_task_id"]
        asked_at = millisecond(named[2] if named else repr(float(row["timestamp"])))
        asked.setdefault(task_id, []).append((asked_at, row))
    ids = list(asked)
    tasks = {row["id"]: row for row in _select_by_ids(_TASK_COLUMNS, "id IN", ids, own)}
    children = _child_spans(ids, own)
    found: list[dict[str, Any]] = []
    for task_id, made in asked.items():
        task = tasks.get(task_id)
        if task is None:
            continue
        ended_at = end_ms(task["end_ts"]) / 1000.0
        mine: list[dict[str, Any]] = []  # the task's estimates so far, oldest first
        for asked_at, row in sorted(made, key=itemgetter(0)):
            read = _read(row["result"] or "")
            agent = read.agent or read.estimate
            answered_ms = end_ms(row["end_ts"])
            if agent is None or read.estimate is None or not answered_ms:
                continue  # no answer yet, "unknown", or an answer without the sentence
            shown = read.estimate
            if row["sea"] != PREDICTOR_SEA:
                shown = TimeLeft(
                    agent.low / LEGACY_WIDENING, agent.best, agent.high * LEGACY_WIDENING,
                )
            known = _features(
                task, children.get(task_id, []), asked_at, agent, _earlier(mine, asked_at),
            )
            mine.append(known | {
                "id": row["id"],
                "answered_at": max(answered_ms / 1000.0, asked_at),
                "model": row["model"] or "",
                "cost": float(row["cost"] or 0.0),
                "shown_low_s": shown.low,
                "shown_best_s": shown.best,
                "shown_high_s": shown.high,
                "ended_at": ended_at,
                "success": task["success"] == 1,
                "actual_s": ended_at - asked_at if ended_at else 0.0,
            })
        found += mine
    found.sort(key=itemgetter("asked_at"))
    return found


def reading(own: persistence._RowFilter) -> Future[list[dict[str, Any]]]:
    """Begin to read :func:`predictions` of the rows *own* keeps; return the read.

    The reads take turns on one thread, and a caller joins the read of
    the same rows that still waits for its turn: that one begins after
    this call, so it finds all that a read of the caller's own would.
    However many estimates are made at once, each waits for two reads at most.
    The callers of one read share its observations: they must not change them.

    Args:
        own: Only the rows this filter keeps (:func:`predictions`).
    """
    # A Stop inside the submission would leave a lock held or the thread unregistered.
    return call_without_injection(locked_call, _waiting_lock, _join_read, own)


def _join_read(own: persistence._RowFilter) -> Future[list[dict[str, Any]]]:
    """Return the waiting read of the rows *own* keeps, a new one when none waits."""
    key = (persistence._current_db_path(), own[0], *own[1])
    if key not in _waiting:
        _waiting[key] = _reader.submit(contextvars.copy_context().run, _begin_read, key, own)
    return _waiting[key]


def _begin_read(key: tuple[object, ...], own: persistence._RowFilter) -> list[dict[str, Any]]:
    """Read :func:`predictions` of the rows *own* keeps; later callers join the next read."""
    with _waiting_lock:
        del _waiting[key]
    return predictions(own=own)


def history(made: list[dict[str, Any]], before: float) -> list[dict[str, Any]]:
    """Return the scored observations among *made* that were known at *before*, oldest first.

    Scored: the task ended successfully after the estimate was asked
    for.  A task that failed or was stopped did not finish the work
    the estimate was about, so its end says nothing about the estimate.
    Known (:func:`known_at`): the task had ended and the estimate's
    own answer was there.

    Args:
        made: Observations (:func:`predictions`).
        before: Only outcomes known by this instant (epoch seconds).
    """
    scored = [
        one for one in made
        if one["success"] and one["actual_s"] > 0 and known_at(one) <= before
    ]
    scored.sort(key=known_at)
    return scored


def query(
    made: list[dict[str, Any]], task_id: str, as_of: float, agent: TimeLeft,
) -> dict[str, Any] | None:
    """Return what is known about an estimate of *task_id* made at *as_of*, or ``None``.

    The same keys, computed the same way, as the first part of an
    observation (see the module docstring), so that an estimate is
    corrected with the very values earlier ones were scored on.

    Args:
        made: The estimates made so far (:func:`predictions`); the
            task's earlier ones are taken from it.
        task_id: The task the estimate is about.
        as_of: When the estimate is asked for (epoch seconds).
        agent: The answering agent's own estimate.

    Returns:
        The dict, or ``None`` when the history has no such task.
    """
    rows = _select_by_ids(_TASK_COLUMNS, "id IN", [task_id])
    if not rows:
        return None
    mine = [one for one in made if one["task_id"] == task_id]
    children = _child_spans([task_id]).get(task_id, [])
    return _features(rows[0], children, as_of, agent, _earlier(mine, as_of))
