# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the history says about the sub-agents of a task: the facts a timeline draws.

:func:`read_run` turns a task's history row, its events and the rows
of its children into a :class:`Run`: the text of the task, when each
sub-agent ran, when a side query started, what the user typed into
the running task, and where the task sat in one tool call while no
sub-agent ran.  Every time is in minutes after the task started; an
event that holds no time is left out.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_summary import end_ms
from kiss.agents.sorcar.merge_conflict_resolver import CONFLICT_TASK_OPENING
from kiss.agents.sorcar.sea_commands import _split_slash_command
from kiss.agents.sorcar.task_digest import (
    _event_ms,
    _start_ms,
    _tool_call_args,
    child_tasks,
    load_task,
)
from kiss.server import access

MERGE = "merge-conflict resolver"
"""The role of the agent the harness ran to resolve the conflicts of merging the task's work."""

WAIT_MINUTES = 10
"""A :class:`Wait` is longer than this."""

OPENING_CHARS = 400
"""How much of a sub-agent's task text :attr:`Agent.opening` keeps."""

_ID_PREFIX = re.compile(r"[0-9a-f]{6,32}")
_NUMBER = re.compile(r"\d+")
# How a tool result opens that started a background job: ``Bash(background=True)``, or a
# command left running when its deadline came (``on_timeout`` or the automatic detach).
_JOB_STARTED = re.compile(
    r"(?:Started|Still running after \S+ left running as) background job (\w+)"
)


@dataclass
class Agent:
    """A sub-agent of the task: one bar of the chart."""

    opening: str
    """How its task text starts (:func:`mask`)."""
    start: float
    end: float
    """The end of the run when the history records no end for it (:attr:`ended` is false)."""
    ended: bool
    role: str = ""
    """:data:`MERGE` for the resolver; a dispatched sub-agent gets its role from the caller."""


@dataclass
class Wait:
    """A stretch in which no sub-agent ran while the task sat in one tool call."""

    start: float
    end: float
    what: str
    """The tool the task was in and, when the call has one, its description."""


@dataclass
class _Call:
    """A tool call of the task."""

    event: dict[str, Any]
    returned: float | None = None
    """When its result came (:func:`_minute`); ``None`` as well for a call that never returned."""


@dataclass
class Run:
    """The facts of one task's run that the timeline shows."""

    task_id: str
    prompt: str
    """The text of the task, whole."""
    minutes: float
    """How long the run is, up to now for a task that has not ended; at least one."""
    agents: list[Agent]
    """In the order they started."""
    queries: list[float]
    """When each side query (a task update, an ``/ask`` question) started."""
    waits: list[Wait]
    inputs: list[tuple[float, str]]
    """What the user sent to the running task, and when; a message reads as it was last edited."""


def mask(text: str) -> str:
    """Return *text* on one line with every number in it written as ``#``.

    Sub-agents dispatched from one template differ in such numbers (a
    round, a section: ``Round-2 fixer G3``), so their masked task
    texts start alike.  The letters beside a number stay: they tell
    a fixer that follows ``FIX2.md`` from a reviewer that follows
    ``REVIEW2.md``.
    """
    return _NUMBER.sub("#", " ".join(text.split()))


def find_task(ref: str) -> dict[str, Any] | str:
    """Return the task *ref* names, with its events, or an ``Error:`` line.

    Args:
        ref: A task id or the first six or more characters of one.
    """
    ref = ref.strip().lower()
    rows = (
        persistence.tasks_matching(id_prefix=ref, limit=2, own=access.caller_rows_sql())
        if _ID_PREFIX.fullmatch(ref) else []
    )
    task = load_task(str(rows[0]["id"])) if len(rows) == 1 else None
    if task is None:
        return (
            f"Error: no single task matches {ref!r}. Pass a task id or the first six or more "
            "characters of one."
        )
    return task


def _gaps(
    start: float, end: float, busy: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return the stretches of ``start..end`` that no interval of *busy* (sorted) covers."""
    gaps = []
    for busy_start, busy_end in busy:
        if busy_start >= end:
            break
        if busy_start > start:
            gaps.append((start, busy_start))
        start = max(start, busy_end)
    if start < end:
        gaps.append((start, end))
    return gaps


def _minute(event: dict[str, Any], start_ms: int) -> float | None:
    """Return when *event* happened, in minutes after *start_ms*; ``None`` when it has no time."""
    at = _event_ms(event)
    return (at - start_ms) / 60000 if at else None


def _over_wait(start: float, end: float) -> bool:
    """Return whether ``start..end`` (minutes) lasts more than :data:`WAIT_MINUTES`.

    The length is compared in whole milliseconds, the unit the events
    record, so a call of exactly ten minutes is no wait whatever the
    rounding of the minutes.
    """
    return round((end - start) * 60000) > WAIT_MINUTES * 60000


def _waits(events: list[dict[str, Any]], agents: list[Agent], start_ms: int) -> list[Wait]:
    """Return the waits of the task whose *events* these are, given its *agents*.

    A ``tool_result`` closes the innermost open call.  The harness runs
    a shell here-document as calls of its own inside the ``Bash`` call,
    so a stretch inside a wait already found is the same wait.  A call
    that never returned (``finish``, an interrupted one) is no wait,
    nor is one when its event or that of its result holds no time.  A
    ``bash_job`` call is described by the call that started its job.
    """
    busy = [(agent.start, agent.end) for agent in agents]
    jobs: dict[str, str] = {}
    calls: list[_Call] = []
    open_calls: list[_Call] = []
    for event in events:
        kind = event.get("type")
        if kind == "tool_call":
            open_calls.append(_Call(event))
            calls.append(open_calls[-1])
        elif kind == "tool_result" and open_calls:
            call = open_calls.pop()
            call.returned = _minute(event, start_ms)
            job = _JOB_STARTED.match(str(event.get("content") or ""))
            if job:
                jobs[job[1]] = str(_tool_call_args(call.event).get("description") or "")
    waits: list[Wait] = []
    for call in calls:
        called, returned = _minute(call.event, start_ms), call.returned
        if called is None or returned is None or not _over_wait(called, returned):
            continue
        args = _tool_call_args(call.event)
        detail = (
            args.get("description") or args.get("question") or jobs.get(str(args.get("job_id")))
        )
        what = f"{call.event.get('name')}: {detail}" if detail else str(call.event.get("name"))
        for gap_start, gap_end in _gaps(called, returned, busy):
            inside = any(w.start <= gap_start and gap_end <= w.end for w in waits)
            if _over_wait(gap_start, gap_end) and not inside:
                waits.append(Wait(gap_start, gap_end, what))
    return waits


def _named(waiting: dict[int, list[str]], names: list[str]) -> list[int]:
    """Return which of the *waiting* messages an event that lists the ids *names* is about.

    The daemon edits, or settles, every message that waits under an
    id it is given, and its event lists all the ids of each of those
    messages.  So the event is about a message when it lists one of
    the message's ids once for each message that waits under that id;
    an id it lists less often is shared with a message it is not
    about.

    Args:
        waiting: The ids each waiting message was sent under, by its place in the inputs.
        names: The ``promptIds`` of the event.

    Returns:
        The places of those messages.
    """
    listed = Counter(names)
    held = Counter(name for ids in waiting.values() for name in ids)
    return [
        message
        for message, ids in waiting.items()
        if any(listed[name] == held[name] for name in ids)
    ]


def _inputs(events: list[dict[str, Any]], start_ms: int) -> list[tuple[float, str]]:
    """Return what the user sent to the running task whose *events* these are, and when.

    A message is a ``prompt`` event flagged ``steer``; one whose event
    holds no time is left out.  While a message waits in the agent's
    queue the user can edit it: a ``steer_edited`` event gives the
    messages it is about (:func:`_named`) a new text, and a
    ``steer_settled`` event is about the ones that wait no longer.  A
    message reads as its last edit left it, and stays the input it
    was sent as, when it was sent.  A ``steer_settled`` event flagged
    ``deleted`` is the user deleting the messages from the queue: the
    agent never read them, so they are no inputs.

    An ``/ask`` question is the side query it started, not an input.
    It never waits in the queue, so a message that reads as one is
    an input when a ``steer_settled`` event names it: it was typed
    before the task had a row, or edited then to read so, and its
    event was recorded with the text the agent read.
    """
    queued = {
        name
        for event in events
        if event.get("type") == "steer_settled"
        for name in event.get("promptIds") or ()
    }
    inputs: list[tuple[float, str]] = []
    # The ids each input that waits for the agent was sent under, by its place in the inputs.
    waiting: dict[int, list[str]] = {}
    deleted: set[int] = set()
    for event in events:
        kind, text = event.get("type"), str(event.get("text") or "")
        names: list[str] = list(event.get("promptIds") or ())
        if kind == "steer_settled":
            for index in _named(waiting, names):
                del waiting[index]
                if event.get("deleted"):
                    deleted.add(index)
        elif kind == "steer_edited":
            for index in _named(waiting, names):
                inputs[index] = (inputs[index][0], text)
        elif kind == "prompt" and event.get("steer"):
            at = _minute(event, start_ms)
            command = _split_slash_command(text)
            asked = command is not None and command[0] == "ask" and command[1]
            if at is not None and (not asked or queued.intersection(names)):
                waiting[len(inputs)] = names
                inputs.append((at, text))
    return [sent for index, sent in enumerate(inputs) if index not in deleted]


def read_run(task: dict[str, Any]) -> Run:
    """Return the :class:`Run` of *task*, a history row with its ``events`` (:func:`find_task`).

    A side-channel child is a side query, except the merge-conflict
    resolver, which worked on the task's result and gets a bar like a
    dispatched sub-agent.  A child with no recorded end (it still
    runs, or its process was killed) ends with the run.  An ``/ask``
    question the user sent is the side query it started, not an input
    to the task (:func:`_inputs`).
    """
    start_ms = _start_ms(task)
    children = sorted(child_tasks(str(task["id"])), key=_start_ms)
    ended = [end_ms(child.get("end_ts")) for child in children]
    run_end = max([end_ms(task.get("end_ts")) or int(time.time() * 1000), *ended])
    minutes = max((run_end - start_ms) / 60000, 1.0)
    agents: list[Agent] = []
    queries: list[float] = []
    for child, child_end in zip(children, ended):
        text = str(child.get("task") or "")
        side = bool(child.get("is_side_channel"))
        began = min(max((_start_ms(child) - start_ms) / 60000, 0.0), minutes)
        if side and not text.startswith(CONFLICT_TASK_OPENING):
            queries.append(began)
            continue
        finished = (child_end - start_ms) / 60000 if child_end else minutes
        agents.append(
            Agent(
                mask(text[:OPENING_CHARS]),
                began,
                max(finished, began),
                bool(child_end),
                MERGE if side else "",
            )
        )
    events = task["events"]
    return Run(
        str(task["id"]),
        str(task.get("task") or ""),
        minutes,
        agents,
        queries,
        _waits(events, agents, start_ms),
        _inputs(events, start_ms),
    )
