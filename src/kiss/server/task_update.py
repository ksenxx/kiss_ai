# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Periodic task updates for the Chats sidebar and Task Progress.

While a chat page shows a running task, its Task Info line (while it
is open; in compact mode the Live card) asks the daemon
(``getTaskUpdate``) for a short progress update.  The update is
the answer of the ``/eta`` agent
(:mod:`~kiss.agents.seas.eta.eta_sea`), the same two-or-three-sentence
answer a user gets with ``/eta <task id>``: what the task has done, and
the time it has left as that SEA estimates it and corrects it with the
outcomes of the tasks that have finished so far.  The SEA's script is
loaded once, when the daemon starts (a script that does not load then
is loaded by the first update that it loads for), and every update
runs it as it was then
(:func:`~kiss.agents.sorcar.sea_commands.load_bundled_sea`):
the estimate is the daemon's own code, so a script that a later
install or checkout leaves on disk answers after the daemon's next
restart, with the modules of its own build, and never with those the
running daemon imported from the build before it.
:class:`TaskUpdateRunner` keeps one update per task. The daemon polls
for running top-level tasks even when no panel is open. The first poll
starts a run; subsequent polls share the answer for as long as it stays
fresh (:attr:`TaskUpdate.due_at`): as long as the task had run when it
was asked for, two minutes at least
(:func:`~kiss.agents.sorcar.eta_aging.fresh_for`), and no longer than
five minutes while a page has the task's chat on its screen or half an
hour while none has (:meth:`TaskUpdateRunner.seen`), unless the user
explicitly refreshes it or puts the chat on screen in the place of
another. Only one run can be in flight per task.

The time left is the last sentence of the answer.  It is cut out of the
text the panel shows (:func:`_split_estimate`) and published as three
finish times (``etaAt``,
``etaLowAt``, ``etaHighAt``) with the instant they count from
(``etaAskedAt``). The sidebar shows the time left by them as it stands
now: aged by how long the task has kept running since that instant
(:mod:`~kiss.agents.sorcar.eta_aging`), not counted down to ``etaAt``.

:func:`run_task_update_sea` runs the agent in-process the way
:func:`~kiss.agents.sorcar.merge_conflict_resolver.run_merge_sea` runs the merge
agent: as a sub-agent of the task, in the task's own chat, so it opens as
a nested tab under the task's tab and its history row nests under the
task's; its spend is attributed to the task.
"""

from __future__ import annotations

import contextlib
import dataclasses
import html
import logging
import re
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any, cast

from kiss.agents.sorcar import eta_aging, time_left
from kiss.agents.sorcar.eta_observations import PREDICTOR_SEA, instant, target_text
from kiss.agents.sorcar.persistence import (
    TASK_USAGE_LOCK,
    task_end_ms,
    task_start_ms,
    usage_totals_event,
)
from kiss.agents.sorcar.sea_commands import evaluate_sea, load_bundled_sea
from kiss.agents.sorcar.sea_settings import SeaError
from kiss.core import singularity, stop_signal, user_context
from kiss.core.locked import _race_delay, locked_call
from kiss.core.tool_interrupt import call_without_injection
from kiss.server import agent_state
from kiss.server.json_printer import stamp_event_ts

log = logging.getLogger(__name__)

# The longest an update stays fresh before a poll triggers the next
# run, while no page has the task's chat on its screen.  A task's first
# update waits for nothing: its first poll runs it, and an update of a
# task's first half hour is fresh for less (``TaskUpdate.due_at``).
UPDATE_INTERVAL_S = eta_aging.LONGEST_FRESH_S
# The longest it stays fresh while a page has the task's chat on its screen.
VISIBLE_UPDATE_INTERVAL_S = 5 * 60.0
# How long a page's word that it shows a task's chat holds.  The page
# repeats it every minute (``TASK_SEEN_MS`` in ``media/main.js``): two
# may be lost before the chat counts as unseen, and a page that went
# away without a word leaves it unseen after this long.
VISIBLE_LEASE_S = 150.0
# USD cap of one run.
UPDATE_BUDGET_USD = 1.0
# The serving speed (``run_speed``) of a run nobody waits for: the panel
# shows the estimate it has, aged, until the answer is in.  The SEA asks
# for the provider's fast lane, which costs about twice as much for the
# same answer two seconds sooner (316 runs asked again both ways,
# 2026-12-21); what the standard rate saves pays for the early runs of a
# task (``eta_aging.fresh_for``).
UNHURRIED_SPEED = "standard"
# Updates of tasks that stopped being polled are dropped after this long.
_PRUNE_AFTER_S = 3600.0
# How often a blocked ``_ChildStopEvent.wait`` re-checks the parent's event.
_PARENT_STOP_POLL_S = 0.1

# ``(parent_agent, task_id, asked_at, stop_event, awaited) -> (answer_html, cost_usd)``.
TaskUpdateSeaRunner = Callable[[Any, str, float, threading.Event, bool], tuple[str, float]]


@dataclasses.dataclass
class TaskUpdate:
    """The Task Info line's update for one task.

    Attributes:
        text: The agent's answer (HTML) without its time-left sentence,
            ``""`` before the first run completes.  A failed run keeps
            the previous answer and its estimate.
        eta_at: ``time.time()`` at which the task most likely finishes,
            by the estimate of the last run that answered (0 = none:
            that answer gave no estimate or said the time is unknown).
        eta_low_at: The earliest plausible finish (0 = no estimate).
        eta_high_at: The latest plausible finish (0 = no estimate).
        eta_asked_at: The instant the estimate counts from, the one its
            run was asked at (0 = no estimate).  A panel ages the
            estimate from it for as long as the task keeps running
            (:func:`kiss.agents.sorcar.eta_aging.aged`).
        error: The failure of the last run, ``""`` when it succeeded.
        finished_at: ``time.time()`` when the last run ended (0 = never).
        fresh_s: The seconds the last run's answer stays fresh from
            ``finished_at`` on, ``interval`` at most (:attr:`due_at`).
        cost: USD spent by the last run.
        running: Whether a run is in flight.
        polled_at: ``time.time()`` of the last poll (for pruning).
        interval: The longest the update stays fresh, in seconds, as
            the last poll found it (:meth:`TaskUpdateRunner._interval`).
    """

    text: str = ""
    eta_at: float = 0.0
    eta_low_at: float = 0.0
    eta_high_at: float = 0.0
    eta_asked_at: float = 0.0
    error: str = ""
    finished_at: float = 0.0
    fresh_s: float = 0.0
    cost: float = 0.0
    running: bool = False
    polled_at: float = 0.0
    interval: float = UPDATE_INTERVAL_S

    @property
    def due_at(self) -> float:
        """Return the next automatic update time, or zero before the first answer.

        The last run's answer is fresh for ``fresh_s``, the time the
        task had run when it was asked for, and for ``interval`` at
        most: a task is asked about again when it is about twice as
        old, and every ``interval`` once it is older than that.
        """
        if not self.finished_at:
            return 0.0
        return self.finished_at + min(self.fresh_s, self.interval)

    @property
    def sig(self) -> str:
        """Return a fingerprint that changes whenever the panel must repaint.

        The answer and its estimate change only when a run ends, which
        changes ``finished_at``.
        """
        return f"{self.finished_at:.3f}:{int(self.running)}"

    def payload(self) -> dict[str, Any]:
        """Return the wire fields of a ``taskUpdate`` reply.

        ``exists`` is true from the runner's first poll on (the daemon's
        sweep's or a page's), which starts the first run: a panel that
        polls meanwhile shows that the update is being prepared
        (``running``), so a task that is seconds old does not look like a
        task without an update.  ``dueAt`` (epoch milliseconds) is the
        time before which no unforced run starts, ``0`` until the first
        run has ended (:attr:`due_at`): as long after the last run as
        the task had run by it, two minutes at least, and five minutes
        at most while a page has the task's chat on its screen, half
        an hour otherwise.
        ``etaAt``, ``etaLowAt`` and ``etaHighAt`` (epoch milliseconds)
        are the estimated finish and its plausible range, all ``0``
        without an estimate, and ``etaAskedAt`` is the instant they
        count from; the panel shows the time left by them, aged by the
        time the task has kept running since.  Each is
        the millisecond nearest to its time: the float of an instant
        plus a time left may lie just under the millisecond it stands
        for.
        """
        return {
            "exists": True,
            "content": self.text,
            "error": self.error,
            "running": self.running,
            "cost": self.cost,
            "updatedAt": int(self.finished_at * 1000),
            "dueAt": int(self.due_at * 1000),
            "etaAt": round(self.eta_at * 1000),
            "etaLowAt": round(self.eta_low_at * 1000),
            "etaHighAt": round(self.eta_high_at * 1000),
            "etaAskedAt": round(self.eta_asked_at * 1000),
            "sig": self.sig,
        }


def starting_update() -> TaskUpdate:
    """Return what the panel is told of a task whose history row is not allocated yet.

    Such a task has no id to keep an update under: its first update runs
    with the first poll after the allocation.  Until then the panel is
    told that this update is being prepared, as it is while that run is
    in flight and under the same fingerprint, so the run's start
    repaints nothing.
    """
    return TaskUpdate(running=True)


def is_side_channel(agent: Any) -> bool:
    """Report whether *agent* runs a side channel of another task.

    A task update's own run, an ``/ask`` answerer and a merge-conflict
    resolver are stamped so (``_subagent_info["side_channel"]``).  The
    panel is given no update about one: with a first update that waits
    for nothing, looking at an update's nested tab would otherwise run
    an update of that update.
    """
    info = getattr(agent, "_subagent_info", None)
    return isinstance(info, dict) and bool(info.get("side_channel"))


def mark_legacy_updates_as_side_channels() -> int:
    """Stamp task-update children persisted before the side-channel flag.

    Rows written by earlier releases of :func:`run_task_update_sea`
    (which ran the ``/task_update`` agent with its prompt template)
    carry ``is_side_channel = 0``, so a task digest lists each of them
    among the task's worker sub-agents.  The daemon calls this once at
    startup; it is idempotent.

    Returns:
        The number of rows newly stamped.
    """
    from kiss.agents.seas.task_update import task_update_sea
    from kiss.agents.sorcar.persistence import _mark_legacy_side_channel_rows

    return _mark_legacy_side_channel_rows(task_update_sea.PROMPT_TEMPLATE)


def charge_side_channel_usage(
    printer: Any,
    task_agent: Any,
    task_id: str,
    budget: float,
    tokens: int,
    steps: int,
    epoch: Any = None,
    tab_id: str = "",
    key: str | None = None,
) -> None:
    """Charge a side channel's spend to the task it worked for.

    A side channel (a task-update run, an ``/ask`` answerer) may end
    before or after its task.  While the task runs, the spend is banked
    on *task_agent*'s live counters (bound to *epoch*), so the task's
    final save and, for a sub-agent task, its parent's fold include
    it.  Once the task has finished, the spend is added to its row and
    to each finished ancestor's row
    (:func:`~kiss.agents.sorcar.persistence._add_late_task_usage`),
    every updated task's tabs get its new totals as a persisted
    ``usage_info``, and a still-running ancestor, when there is one,
    banks the spend on its live agent.  A running task's new totals
    are broadcast as its own ``usage_info`` (recorded and persisted),
    so its replayed transcript ends with the cost its row will store.  A task
    with no row at all (a run that persists none) is banked on its
    live agent like an unfinished one; one whose row is sealed away
    under its user's key has the spend kept for the day the row is back
    (:func:`~kiss.agents.sorcar.persistence._add_late_usage`), and
    nothing is banked.  The row check and the bank are
    one section under ``TASK_USAGE_LOCK``, which the task's final save
    holds from reading its counters to writing its row: a save that
    comes first leaves the finished row for the charge to add to, one
    that comes second reads the bank.  A charge that fails (a row update, a usage
    broadcast, a chat-event write) is logged, never raised: it must not
    cost the caller what follows it, the tabs' ``subagentDone`` or the
    ``/ask`` answer panel.

    A charge made with a *key* counts once however often it is made: the
    live ledger counts the key once, the finished rows take it in one
    transaction that leaves the key as its receipt
    (:func:`~kiss.agents.sorcar.persistence._add_keyed_task_usage`), and
    what a running ancestor owes is recorded there and banked like a
    remote sub-agent's growth (:func:`_bank_remote_charge`).  A key the
    charge's ledger holds is charged nowhere again (:func:`_key_on_ledger`):
    its row may have finished since, from a snapshot of that ledger.

    Args:
        printer: The printer that shows the task's tabs, or ``None``.
        task_agent: The live agent of the task *task_id*, or ``None``
            when the spend is already on that agent's counters (the
            task's own agent charging spend made after its row was
            saved): an unfinished row's final save then includes it,
            and a finished row takes it without a retained charge,
            since every later snapshot of that ledger carries it
            (:func:`~kiss.agents.sorcar.persistence._add_late_task_usage`'s
            ``banked``).
        task_id: The task's persisted ``task_history`` row id.
        budget: USD spent.
        tokens: Tokens spent.
        steps: Steps taken.
        epoch: *task_agent*'s usage epoch captured when the side channel
            started (see ``RelentlessAgent._attribute_usage``), or
            ``None`` for its current one.
        tab_id: A tab the caller found still showing *task_id* (the tab
            of its Merge), which gets the task's new totals besides the
            tabs watching it, also once its subscription lapsed (a few
            minutes after the task ended), or ``""``.
        key: The key of a charge its caller may make again (a side
            call a stop ended), or ``None``.
    """
    if not task_id or (budget <= 0 and tokens <= 0 and steps <= 0):
        return
    try:
        locked_call(
            TASK_USAGE_LOCK, _charge_locked,
            printer, task_agent, task_id, budget, tokens, steps, epoch, tab_id, key,
        )
    except Exception:
        log.warning("side-channel spend of task %s not charged", task_id, exc_info=True)


def _charge_locked(
    printer: Any,
    task_agent: Any,
    task_id: str,
    budget: float,
    tokens: int,
    steps: int,
    epoch: Any,
    tab_id: str,
    key: str | None,
) -> None:
    """Charge the spend to the row or the live agent (``TASK_USAGE_LOCK`` held).

    See :func:`charge_side_channel_usage` for the arguments.
    """
    from kiss.agents.sorcar.persistence import (
        _add_keyed_task_usage,
        _add_late_usage,
        _unpublished_keyed_charge,
    )

    charge = 0
    if key:
        # The caller's second charge of a key: the first is counted already, on
        # the ledger (this bridge banks there only with a live agent) or in the row.
        if task_agent is not None and _key_on_ledger(task_agent, epoch, key):
            return  # the ledger's snapshot is the row's totals, or will be
        charged = _add_keyed_task_usage(task_id, key, tokens, budget, steps)
        if charged is None:
            # The row kept the key as its receipt.  A Stop may have cut the
            # first charge between its commit and its publication: publish
            # the rows' totals their latest usage events still miss.
            stale, running, owed = _unpublished_keyed_charge(task_id, key)
            # As the first charge's events: they carry the share, under the
            # key, only when it went to the running ancestor's live agent.
            state = agent_state.get(running) if owed else None
            owed = state is not None and state.agent is not None
            if owed:
                stale = _unpublished_keyed_charge(task_id, key, by_key=True)[0]
            _publish_rows(
                printer, task_id, tab_id, stale,
                {"cost": budget, "tokens": tokens, "steps": steps} if owed else None,
                key=key,
            )
            return
        updated, running, charge = charged
    else:
        added = _add_late_usage(task_id, tokens, budget, steps, banked=task_agent is None)
        if added is None:
            return  # kept for the row, which is sealed away: nothing to bank or to publish
        updated, running = added
    _publish_charge(
        printer, task_agent, task_id, budget, tokens, steps, epoch, tab_id, updated, running,
        charge=charge, key=key,
    )


def _key_on_ledger(task_agent: Any, epoch: Any, key: str) -> bool:
    """Whether the ledger a keyed charge of *task_agent* is banked on holds *key*.

    That ledger is *epoch*, or without one *task_agent*'s current epoch
    (``RelentlessAgent._attribute_usage``).  A bank on it leaves no
    receipt in the row, but the row's final save writes a snapshot of
    it under ``TASK_USAGE_LOCK``, which the caller holds: the totals of
    a row finished since hold the key, where a second add would double
    it, and those of a running row will.
    """
    from kiss.agents.sorcar.relentless_agent import _ledger_totals_and_banked, _UsageLedger

    ledger = epoch if isinstance(epoch, _UsageLedger) else task_agent._usage_epoch()
    return _ledger_totals_and_banked(ledger, key)[3]


def _publish_live_totals(printer: Any, agent: Any, task_id: str) -> None:
    """Broadcast *agent*'s live totals as a ``usage_info`` of *task_id*: one read-and-record step.

    Called under the offsets' publish lock (``_OFFSET_PUBLISH_LOCK``), the
    state lock and *printer*'s ``delivery_lock``, taken in that order: the
    printer resolves the task's persisted id under the state lock, which
    every path takes before a printer's lock (a viewer that attaches holds
    it while it waits for the delivery lock).  The event carries the ledger the
    totals rest on (the in-flight session's counters excluded), as a
    per-step event's stamp: a killed task's orphan recovery adopts this
    event's totals and reads from the stamp which remote charges they
    hold (``persistence._usage_event_offsets``).  Every bank holds the
    publish lock, so none lands between the stamp and the totals.  Every
    event of the task is recorded under the delivery lock, so a step's
    ``usage_info`` is recorded wholly before the read (its session's
    counters are in these totals) or behind this event: with the totals
    read first and broadcast later, a step recorded in between was
    followed in the transcript by these lower totals.  A step waits
    there for this read, which takes no lock, and the record alone,
    never for a bank.
    """
    from kiss.agents.sorcar.sorcar_agent import _live_agent_usage

    snapshot = getattr(agent, "usage_snapshot", None)
    stamp = list(cast("Iterable[float | int]", snapshot())) if callable(snapshot) else None
    live_budget, live_tokens, live_steps = _live_agent_usage(agent)
    event = usage_totals_event(task_id, live_tokens, live_budget, live_steps)
    if stamp is not None:
        event["banked"] = stamp
    printer.broadcast(event)


def _publish_charge(
    printer: Any,
    task_agent: Any,
    task_id: str,
    budget: float,
    tokens: int,
    steps: int,
    epoch: Any,
    tab_id: str,
    updated: list[tuple[str, int, float, int]],
    running: str,
    charge: int = 0,
    key: str | None = None,
) -> None:
    """Bank on the live agent what the rows did not take, and publish the new totals.

    The second half of :func:`_charge_locked` (``TASK_USAGE_LOCK``
    held): *updated* and *running* are what the row charge returned
    (:func:`~kiss.agents.sorcar.persistence._add_late_task_usage`), the
    other arguments :func:`charge_side_channel_usage`'s.  *charge* is
    the ``remote_charges`` id of what the running row owes (a remote
    sub-agent's growth, a keyed charge's share of a running ancestor),
    banked through :func:`_bank_remote_charge`; ``0`` for a spend
    banked on the ledger directly, under *key* when it has one.
    """
    from kiss.agents.sorcar.relentless_agent import _OFFSET_PUBLISH_LOCK
    from kiss.agents.sorcar.sorcar_agent import _attribute_sub_usage

    _race_delay()  # test hook: widens the row-check-to-bank window
    if not updated and not running:
        # No row for the task (its run persists none, or has not
        # saved one yet): the live agent is the only place the
        # spend can go, exactly as for an unfinished row.
        running = task_id
    banked = False
    if running:
        # The running task's final save waits for ``TASK_USAGE_LOCK``,
        # held here: it reads its counters with this bank on them.
        if running == task_id:
            agent = task_agent
        else:
            state = agent_state.get(running)
            agent = state.agent if state is not None else None
            epoch = None
        if agent is None:
            # No agent for the task's own row: the spend is already on
            # the counters its final save reads (see ``task_agent``).
            if running != task_id:
                log.warning(
                    "side-channel spend of task %s not charged to running "
                    "task %s: no live agent", task_id, running,
                )
        else:
            if charge:
                _bank_remote_charge(agent, charge, budget, tokens, steps)
            else:
                _attribute_sub_usage(agent, budget, tokens, steps, epoch=epoch, key=key)
            banked = True
            if printer is not None:
                # Publish the new totals (banked plus the in-flight
                # session's) as one of the running task's own
                # events, recorded and persisted like its other
                # usage events: the task may already be past its
                # last one, and both its replayed transcript and a
                # ``run_agent`` caller waiting on it
                # (daemon_client.run) take the cost from the latest.
                locked_call(
                    _OFFSET_PUBLISH_LOCK, locked_call, agent_state.STATE_LOCK,
                    locked_call, printer.delivery_lock,
                    _publish_live_totals, printer, agent, running,
                )
    _publish_rows(
        printer, task_id, tab_id, updated,
        # The spend was banked on the running ancestor above, so a
        # ``run_agent`` caller still waiting on this row's task must
        # not fold it again (daemon_client._net_totals subtracts it).
        {"cost": budget, "tokens": tokens, "steps": steps} if banked else None,
        key=key,
    )


def _broadcast_to_open_tab(printer: Any, event: dict[str, Any], task_id: str, tab_id: str) -> None:
    """Under ``STATE_LOCK``: broadcast *event* to *task_id*'s tabs, and to *tab_id* unless closed.

    A close marks the tab's state under that lock: one made after the
    caller looked at the tab either waits for this delivery or is
    seen by it, so a closed tab is not sent the totals.
    """
    state = agent_state.find_by_tab(tab_id) if tab_id else None
    open_tab = tab_id if state is not None and not state.frontend_closed else ""
    printer.broadcast_transient(event, task_id=task_id, current_tab=open_tab)


def _publish_rows(
    printer: Any,
    task_id: str,
    tab_id: str,
    updated: list[tuple[str, int, float, int]],
    ancestor_charged: dict[str, Any] | None,
    key: str | None = None,
) -> None:
    """Broadcast and persist a ``usage_info`` with each updated row's new totals.

    Args:
        printer: The daemon's printer, or ``None``.
        task_id: The task the charge was for (its tab is *tab_id*).
        tab_id: The tab of *task_id*.
        updated: ``(id, tokens, cost, steps)`` of each finished row charged.
        ancestor_charged: The charge banked on a running ancestor, which
            each event carries, or ``None``.
        key: The charge's key, which an event carrying *ancestor_charged*
            carries as ``charge_key``: a retry that publishes the event
            again (:func:`_charge_locked`) is then subtracted once by a
            ``run_agent`` caller (``daemon_client._net_totals``).
    """
    from kiss.agents.sorcar.persistence import _append_chat_event

    for row_id, row_tokens, row_cost, row_steps in updated:
        # ``taskId``: the tab that showed this row may already run a
        # newer task, whose cost this late event must not overwrite
        # (the chat page drops usage events of another task).
        event = usage_totals_event(row_id, row_tokens, row_cost, row_steps)
        if ancestor_charged is not None:
            event["ancestor_charged"] = dict(ancestor_charged)
            if key:
                event["charge_key"] = key
        stamp_event_ts(event)
        if printer is not None:
            locked_call(
                agent_state.STATE_LOCK, _broadcast_to_open_tab,
                printer, event, row_id, tab_id if row_id == task_id else "",
            )
        _append_chat_event(dict(event), task_id=row_id)
    if updated and printer is not None:
        printer.broadcast({"type": "tasks_updated"})


REMOTE_USAGE_WINDOW_S = 7 * 86400.0
"""How long after its fold a sub-agent run on another machine is still asked for late spend."""

REMOTE_USAGE_FULL_SWEEP_S = 3600.0
"""Least seconds between the syncs that ask for every recorded sub-agent, however old.

A sub-agent's row can be charged long after its dispatch (an ``/ask``
about an old task); the syncs between sweeps ask only for those of the
last :data:`REMOTE_USAGE_WINDOW_S` seconds, so a busy history costs the
machines one full pass an hour at most.
"""

_last_full_sweep: dict[str, float] = {}
"""When each machine (by name) last got a full sweep (epoch seconds)."""

REMOTE_USAGE_BATCH = 500
"""The most task ids one ``getTaskUsage`` request carries (the machine answers for 500)."""

REMOTE_USAGE_NESTED_INTERVAL_S = 60.0
"""Least seconds between the syncs another daemon's ``getTaskUsage`` starts here.

Such a request starts a sync of this daemon's own remote sub-agents (a
nested dispatch: the asking daemon's next request sees their late
spend), which asks the machines in turn; the interval keeps two daemons
registered with each other from asking each other without end.
"""

_remote_sync_lock = threading.Lock()
"""Held by the one remote-usage sync running (:func:`start_remote_usage_sync`)."""

_last_sync_started = 0.0
"""When the last remote-usage sync started (epoch seconds; set with the lock held)."""


def start_remote_usage_sync(printer: Any, machines: list[Any], min_interval: float = 0.0) -> None:
    """Run :func:`sync_remote_subtask_usage` for each of *machines* on a thread of its own.

    Called on every first-page refresh of the CHATS panel and every
    Spend refresh, which must not wait on the machines, and, with
    *min_interval* :data:`REMOTE_USAGE_NESTED_INTERVAL_S`, when another
    daemon asks for usage (``getTaskUsage``).  A call that comes while a
    sync still runs, or within *min_interval* seconds of the last one's
    start, starts none: a later one catches up.
    """
    global _last_sync_started
    if not machines or not _remote_sync_lock.acquire(blocking=False):
        return
    if min_interval > 0 and time.time() - _last_sync_started < min_interval:
        _remote_sync_lock.release()
        return
    _last_sync_started = time.time()
    try:
        threading.Thread(
            target=_sync_machines, args=(printer, machines), name="remote-usage-sync", daemon=True,
        ).start()
    except RuntimeError:  # pragma: no cover — thread exhaustion
        _remote_sync_lock.release()


def _sync_machines(printer: Any, machines: list[Any]) -> None:
    """Sync each of *machines* in turn, then let the next sync start."""
    try:
        for machine in machines:
            sync_remote_subtask_usage(printer, machine)
    finally:
        _remote_sync_lock.release()


def sync_remote_subtask_usage(printer: Any, machine: Any) -> None:
    """Charge local parents the spend their sub-agents on *machine* got after the fold.

    A ``run_agent(machine=...)`` sub-agent's row lives on the machine;
    the local parent folds the totals the dispatch returns with and
    records them (``remote_subtasks``,
    :func:`~kiss.agents.sorcar.persistence._record_remote_subtask`).
    Once the dispatch returned, nothing reaches this daemon from that
    run any more: its stream is unbound, and on the machine a late
    charge to the row (an ``/ask`` answer or task update finishing
    after it) stops at the parent, which has no row there.  So the
    machine is asked (``getTaskUsage``) for the current totals of the
    sub-agents recorded in the last :data:`REMOTE_USAGE_WINDOW_S`
    seconds (every recorded one, at most once per
    :data:`REMOTE_USAGE_FULL_SWEEP_S`), and each one's growth over its record is charged to its
    parent (:func:`charge_remote_subtask_usage`).  A machine that
    cannot be reached, or an older daemon that does not know the
    command, charges nothing now; a later sync catches up.
    """
    from kiss.agents.sorcar.machines import MachineError, link_for
    from kiss.agents.sorcar.persistence import _remote_subtask_ids
    from kiss.server import users

    # Asked as this machine's owner: a link's command that names no user is nobody's there.
    asker = {"user": users.owner_now(), "isOwner": True}
    now = time.time()
    full = now - _last_full_sweep.get(machine.name, 0.0) >= REMOTE_USAGE_FULL_SWEEP_S
    ids = _remote_subtask_ids(machine.name, 0.0 if full else now - REMOTE_USAGE_WINDOW_S)
    # In batches of the most task ids one getTaskUsage answers for, so no
    # record is left out however many there are.
    for start in range(0, len(ids), REMOTE_USAGE_BATCH):
        batch = ids[start:start + REMOTE_USAGE_BATCH]
        try:
            reply = link_for(machine).request(
                {"type": "getTaskUsage", "taskIds": batch, **asker}, "taskUsage", errors=True,
            )
        except MachineError as exc:
            log.info("late spend of the sub-agents on %s not synced: %s", machine.name, exc)
            return
        tasks = reply.get("tasks")
        if not isinstance(tasks, dict):
            return
        for task_id in batch:
            usage = tasks.get(task_id)
            if isinstance(usage, dict):
                charge_remote_subtask_usage(printer, task_id, usage)
    if full:  # only a sweep that reached the end counts: a failed one is retried
        _last_full_sweep[machine.name] = now


def charge_remote_subtask_usage(printer: Any, task_id: str, usage: dict[str, Any]) -> None:
    """Charge the parent of *task_id*, a sub-agent on another machine, its spend not yet folded.

    *usage* is the machine's report of the sub-agent's row: cumulative
    ``cost``, ``tokens`` and ``steps`` and their split by model
    (``models``).  Its growth over the recorded totals goes to the
    parent the way a side channel's spend does
    (:func:`charge_side_channel_usage`): added to its row and its
    finished ancestors' in the transaction that moves the record up
    (:func:`~kiss.agents.sorcar.persistence._charge_remote_subtask`,
    so a report seen twice charges once, one equal to the fold charges
    nothing, and a daemon that dies mid-way charges it next time), and
    banked on its live agent while it runs.  What a running row owes
    is recorded in that transaction too and banked through
    :func:`_bank_remote_charge`, so that the row's final save or orphan
    recovery settles it into the row exactly once, whatever the daemon
    lived through.  Failures are logged, never raised.
    """
    try:
        locked_call(TASK_USAGE_LOCK, _charge_remote_locked, printer, task_id, usage)
    except Exception:
        log.warning("late spend of remote sub-agent %s not charged", task_id, exc_info=True)


def _charge_remote_locked(printer: Any, task_id: str, usage: dict[str, Any]) -> None:
    """:func:`charge_remote_subtask_usage` with ``TASK_USAGE_LOCK`` held."""
    from kiss.agents.sorcar.persistence import _charge_remote_subtask, _safe_float, _safe_int

    charged = _charge_remote_subtask(
        task_id, _safe_float(usage.get("cost")), _safe_int(usage.get("tokens")),
        _safe_int(usage.get("steps")), usage.get("models"),
    )
    if charged is None:
        return
    parent_id, cost, tokens, steps, updated, running, charge = charged
    if cost <= 0 and tokens <= 0 and steps <= 0:
        return
    state = agent_state.get(parent_id)
    _publish_charge(
        printer, state.agent if state is not None else None, parent_id, cost, tokens, steps,
        None, "", updated, running, charge=charge,
    )


def _bank_remote_charge(agent: Any, charge: int, budget: float, tokens: int, steps: int) -> None:
    """Bank remote charge *charge* (its growth *budget*, *tokens*, *steps*) on *agent*'s ledger.

    The charge is marked banked first, with the ledger totals it is
    banked over (:func:`~kiss.agents.sorcar.persistence._mark_remote_charge_banked`),
    and the mark, the bank and its publication of the agent's offsets
    happen under the offsets' publish lock: no other publication of
    the task's totals lands in between, so every usage event the task
    stamps with its ledger carries offsets at most those totals
    (published before) or at least them plus the charge (published
    after), and the run's closing event carries the ledger itself.
    That is what lets the row's orphan recovery tell, for each
    persisted usage event, which charges its totals hold
    (:func:`~kiss.agents.sorcar.persistence._charges_held_by_usage_event`
    — exact on stamped events and the closing event, conservative on
    an unstamped one from an intermediate build before the stamp),
    whenever the process died: before the mark (unmarked, never
    banked), between the mark and the bank (marked, no event holds
    it) or after the bank.  The ledger counts the charge's key once,
    and the task's final save, a snapshot of the ledger, holds every
    marked charge and no other.  ``TASK_USAGE_LOCK`` is held, as for
    every bank of a late charge.  The publish lock is taken in slices:
    the caller may be a task thread (a keyed charge's share of a
    running ancestor), which a Stop must reach while it waits.

    Args:
        agent: The running row's live agent (a ``RelentlessAgent``).
        charge: The ``remote_charges`` id of the growth.
        budget: The growth's USD.
        tokens: The growth's tokens.
        steps: The growth's steps.
    """
    from kiss.agents.sorcar import sorcar_agent
    from kiss.agents.sorcar.relentless_agent import _OFFSET_PUBLISH_LOCK

    locked_call(
        _OFFSET_PUBLISH_LOCK, sorcar_agent._bank_remote_charge,
        agent, charge, budget, tokens, steps,
    )


def _update_model_config(
    sea_config: dict[str, Any] | None, inherited: dict[str, Any] | None, awaited: bool,
) -> dict[str, Any] | None:
    """Return the model configuration of an update child: the SEA's laid over the *inherited* one.

    *inherited* is the parent's configuration when the child runs the
    parent's model, else ``None``.  The SEA's configuration
    (``/eta``'s ``run_effort``) is laid over it as a ``/eta`` typed in
    the task's chat has it laid over the model's own
    (:func:`~kiss.core.models.model.framework_flags_over`), at
    :data:`UNHURRIED_SPEED` for a run that is not *awaited*.
    """
    from kiss.core.models.model import framework_flags_over

    if not awaited:
        sea_config = {**(sea_config or {}), "run_speed": UNHURRIED_SPEED}
    return framework_flags_over(sea_config, inherited) or inherited


def _helper(cut: threading.Event) -> contextlib.AbstractContextManager[bool]:
    """Return the block the update child of this thread runs in; it says whether one may be made.

    A guest's files are sealed by a module of its own
    (``multiuser.user_store``, :mod:`kiss.core.singularity`), which is
    told of the child for the block: it sets *cut* to end the child
    before it locks files that have a key of their user's, and says no
    for files that are locked.  The owner has no such files (no guest
    context), and an installation without that module seals none: the
    block is nothing then.
    """
    ctx = user_context.current()
    stores = None if ctx is None else singularity.module("multiuser.user_store")
    if ctx is None or stores is None:
        return contextlib.nullcontext(True)
    helping: contextlib.AbstractContextManager[bool] = stores.helper(ctx.store, cut)
    return helping


def run_task_update_sea(
    parent_agent: Any, task_id: str, asked_at: float = 0.0,
    stop_event: threading.Event | None = None, awaited: bool = True,
) -> tuple[str, float]:
    """Ask the ``/eta`` agent what *task_id* has done and how long it still needs, in-process.

    The child is a :class:`~kiss.agents.sorcar.chat_sorcar_agent.ChatSorcarAgent`
    stamped like a ``run_parallel`` child (``_tab_id`` /
    ``_subagent_info``) and resumed on *parent_agent*'s chat, so the
    frontend opens it as a nested tab of the task's tab and its history
    row nests under the task's row in the same chat.  The stamp marks it
    a side channel: its answer lives in the Task Info line, not in its
    tab.  It is configured exactly like a ``/eta``
    typed into the task's chat (:mod:`~kiss.agents.seas.eta.eta_sea`'s
    methods: its system prompt, the ``task_context`` tool and ``finish``
    only, the hook that corrects the estimate, no memory, browser or
    sub-agents), capped at :data:`UPDATE_BUDGET_USD`, with the parent's
    model unless the script sets one and the script's model
    configuration (its ``run_effort``) laid over the parent's
    (:func:`_update_model_config`: at the standard serving rate unless
    the run is *awaited*), in the parent's work dir.  Its
    prompt names the task and the instant it is asked at, and its row
    carries the SEA's name: that is how
    :mod:`~kiss.agents.sorcar.eta_observations` finds the estimate again
    to score it once the task has ended.

    The child runs on the update thread, which is bound first to a stop
    event of its own that observes *stop_event*, the task's
    (:class:`_ChildStopEvent`): a Stop on the task's tab reaches the
    child the way it reaches a ``run_parallel`` child (every stop check
    of the child's loop polls that event), so a stopped task never
    leaves its update child calling the model until its budget cap;
    a Stop on the child's own nested tab sets only the child's event,
    so the task and its other children keep running.  So does the
    module that locks a guest's files, which ends the guest's update
    first; files that are locked get none (:func:`_helper`).

    Its spend is charged to the task whatever way the run ends.  While
    the task still runs it is banked on *parent_agent*'s live counters,
    bound to the usage epoch captured at the start (a parent that has
    since reset for its next task discards it instead of billing that
    task); the task's final save then writes those totals to its row.
    When the task finished while the update ran (its row already holds
    the final totals) the spend is added to the row and its finished
    ancestors instead (see :func:`charge_side_channel_usage`), so it is
    counted once, whenever the update ends.

    Args:
        parent_agent: The agent of the running task to report on.
        task_id: That task's persisted ``task_history`` row id.
        asked_at: The instant the question is asked at
            (:func:`~kiss.agents.sorcar.eta_observations.instant`),
            which the prompt names and the estimate counts from; 0 asks
            at the moment of the call.
        stop_event: The stop event of the run the task is on, as the
            poll that started the update found it
            (:func:`_run_stop_event`).  By now the task may be over
            (stopped, ended by itself, or on its next block's row) and
            its state and agent on the tab's next run: the registry is
            asked once more, after everything the update takes from
            the agent was read, and a task no longer on that run is
            left alone.  ``None`` observes no task and asks nothing.
        awaited: Whether somebody waits for the answer (a task's first
            update, the panel's refresh button): such a run keeps the
            serving speed the script asks for, any other runs at
            :data:`UNHURRIED_SPEED`.

    Returns:
        ``(answer, cost)``: the child's ``finish`` summary and the USD
        it spent.

    Raises:
        KeyboardInterrupt: The task is no longer on the run of
            *stop_event*, or the files of the guest it ran for are
            locked; no child was made.
        OSError, TimeoutError: Nobody could tell whether the files of
            that guest are locked (their folder cannot be looked at,
            or they were being opened or locked for longer than the
            module that locks them waits); no child was made.
        Exception: Whatever the child's run raised (after the spend was
            attributed), with that spend in USD as its
            ``task_update_cost`` attribute.
        RuntimeError: The child's run returned a failure (``success:
            false``: ``SorcarAgent.run`` answers an error of its loop
            with one, as a child that could not answer does), with that
            result's text without its markup and the spend likewise.
    """
    child_stop = _ChildStopEvent(stop_event)
    with _helper(child_stop) as may_run:
        if not may_run:
            raise KeyboardInterrupt
        return _run_update_child(parent_agent, task_id, asked_at, stop_event, child_stop, awaited)


def _run_update_child(
    parent_agent: Any, task_id: str, asked_at: float,
    stop_event: threading.Event | None, child_stop: threading.Event, awaited: bool,
) -> tuple[str, float]:
    """Make and run the child of :func:`run_task_update_sea`, whose stop event is *child_stop*."""
    from kiss.agents.sorcar.agent_dispatch import model_snapshot
    from kiss.agents.sorcar.chat_sorcar_agent import (
        ChatSorcarAgent,
        _parse_result,
        _result_summary_text,
    )
    from kiss.agents.sorcar.sorcar_agent import (
        _live_agent_usage,
        _notify_subagent_done,
        _persisted_task_id,
        subagent_parent_tab_id_of,
    )

    printer = getattr(parent_agent, "printer", None)
    # The tab the chat pages show the parent under — for a sub-agent
    # parent its ``{parent}__sub_{task}`` tab, never its synthetic id.
    parent_tab_id = subagent_parent_tab_id_of(parent_agent)
    # One snapshot of the parent's model and configuration: its ``set_model``
    # may be running on the task's thread.  Its record of whose endpoint
    # that is is not taken: the child has no ``set_model`` or ``run_agent``.
    parent_model, parent_config, _ = model_snapshot(parent_agent)
    chat_id = str(getattr(parent_agent, "chat_id", "") or "")
    work_dir = str(getattr(parent_agent, "work_dir", "") or ".")
    epoch_getter = getattr(parent_agent, "_usage_epoch", None)
    epoch = epoch_getter() if callable(epoch_getter) else None
    # Everything the update takes from the agent is read by here, and
    # the run is looked up after it: a task that ended by itself or went
    # on under its next block's row set no stop event, and its agent may
    # be on the tab's next run.  Still on its run now, the agent was on
    # it at each read above; else nothing read is used and no child made.
    if stop_event is not None and _live_run_event(task_id) is not stop_event:
        raise KeyboardInterrupt
    # Before the child is built: the agent captures its thread's event
    # at construction for its tools, and the printer bridge records it
    # as the child's own registry state's ``stop_event`` — the event a
    # Stop on the child's nested tab sets, so it must not be the
    # parent's own object.
    stop_signal.set_thread_stop_event(child_stop)
    sub_tab_id = f"task-{task_id}__update-{int(time.time() * 1000)}"
    target = target_text(task_id, asked_at or instant(time.time()))
    ask = evaluate_sea([load_bundled_sea("eta")], target, task_id)
    ask_settings = ask.settings
    model_name = str(ask_settings.get("model") or parent_model)
    agent = ChatSorcarAgent("Task update")
    agent._tab_id = sub_tab_id
    agent.sea_name = PREDICTOR_SEA
    # A side channel like the ``/ask`` answerer: its answer lands in the
    # Task Info line.
    agent._subagent_info = {
        "parent_task_id": task_id,
        "parent_tab_id": parent_tab_id,
        "reviewer": False,
        "side_channel": True,
    }
    agent.resume_chat_by_id(chat_id)
    result = ""
    try:
        result = agent.run(
            prompt_template=ask.prompt,
            model_name=model_name,
            work_dir=work_dir,
            printer=printer,
            # The SEA's ``none`` tool profile: its ``tools()`` and
            # ``finish`` are the whole tool set, no built-in tools.
            tools_hook=ask.tools_hook,
            llm_call_hook=ask.llm_call_hook,
            tool_call_hook=ask.tool_call_hook,
            llm_response_hook=ask.llm_response_hook,
            append_basic_tools=False,
            tool_profile=ask_settings["tool_profile"],
            max_budget=UPDATE_BUDGET_USD,
            model_config=_update_model_config(
                ask_settings.get("model_config"),
                parent_config if model_name == parent_model else None,
                awaited,
            ),
            system_prompt_hook=ask.system_prompt_hook,
            web_tools=ask_settings["use_web_tools"],
            use_memory=ask_settings["use_memory"],
            compaction=ask_settings.get("compaction", True),
        )
    except BaseException as exc:
        # A stopped or failed run spent too: the panel shows it.
        exc.task_update_cost = _live_agent_usage(agent)[0]  # type: ignore[attr-defined]
        raise
    finally:
        budget, tokens, steps = _live_agent_usage(agent)
        try:
            charge_side_channel_usage(
                printer, parent_agent, task_id, budget, tokens, steps, epoch=epoch,
            )
        finally:
            # Whatever the charge did: without ``subagentDone`` every
            # surface watching the parent keeps the child's nested tab
            # open, spinner and all.
            if printer is not None:
                _notify_subagent_done(
                    printer, _persisted_task_id(agent), sub_tab_id, model_name,
                    parent_tab_id,
                )
    parsed = _parse_result(result)
    answer = _result_summary_text(result, parsed)
    if parsed and parsed.get("success") is False:
        # The run's own failure, returned as a result: no report on the
        # task.  The panel shows an error as text.
        failure = RuntimeError(" ".join(html.unescape(re.sub(r"<[^>]+>", " ", answer)).split()))
        failure.task_update_cost = budget  # type: ignore[attr-defined]
        raise failure
    return answer, budget


class _ChildStopEvent(threading.Event):
    """The stop event of an in-process child: its own, observing its parent's.

    ``set`` (a Stop on the child's nested tab) sets only this event, so
    the parent task and its other children keep running; ``is_set``
    and ``wait`` also report the *parent* event once set (a Stop on the
    task's tab), so the child ends with its task.  ``wait`` polls the
    parent in bounded slices of :data:`_PARENT_STOP_POLL_S`, since a
    ``set`` of the parent never wakes this event's own condition.

    Args:
        parent: The parent task's stop event, or ``None`` for a child
            of no running task (nothing to observe).
    """

    def __init__(self, parent: threading.Event | None) -> None:
        super().__init__()
        self._parent = parent

    def is_set(self) -> bool:
        """Return whether this event or the parent's is set."""
        return super().is_set() or (self._parent is not None and self._parent.is_set())

    def wait(self, timeout: float | None = None) -> bool:
        """Block until this event or the parent's is set, or *timeout* seconds pass.

        Args:
            timeout: Seconds to wait at most; ``None`` waits until set.

        Returns:
            Whether the event (own or parent's) is set.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.is_set():
            slice_s = _PARENT_STOP_POLL_S
            if deadline is not None:
                slice_s = min(slice_s, deadline - time.monotonic())
                if slice_s <= 0:
                    return False
            # The update's thread waits here, and its Stop is injected: raised
            # as a slice takes the event's lock, it would leave that lock held.
            call_without_injection(super().wait, slice_s)
        return True


def _run_stop_event(task_id: str) -> threading.Event | None:
    """Under ``STATE_LOCK``: the stop event of the run *task_id* is on, ``None`` when it is on none.

    The registry names the task's run and its event in one hold.  Read
    later, on the update's thread, a task stopped and released in
    between had no event left to observe, and its state and its agent
    may have been on the tab's next run by then.  A running task that
    has no stop event (its thread is bound to none) gets one that is
    never set.  The event also names the run: asked again, a task still
    on the same run gets the same object (:func:`run_task_update_sea`).
    """
    state = agent_state.agent_states.get(task_id)
    if state is None or not state.running():
        return None
    return state.stop_event if state.stop_event is not None else _NEVER_STOPPED


_NEVER_STOPPED = threading.Event()
"""The stop event of a running task whose thread is bound to none."""


def _live_run_event(task_id: str) -> threading.Event | None:
    """Return the stop event of the run *task_id* is on, ``None`` when it is on none or is over.

    A finished ``<task>`` block of a prompt that goes on keeps its
    state, its event and its agent until the next block has a row of
    its own, and the agent is on that block by then.  The row's end on
    record tells: it is read after the registry (and outside
    ``STATE_LOCK``), so a task without one was on this run until then.
    """
    event = locked_call(agent_state.STATE_LOCK, _run_stop_event, task_id)
    return None if event is None or task_end_ms(task_id) else event


_NO_ESTIMATE = (0.0, 0.0, 0.0)


def _split_estimate(answer: str, asked_at: float) -> tuple[str, tuple[float, float, float]]:
    """Take the time-left sentence off the end of *answer* and date its estimate.

    The sentence is the answer's last one, as
    :func:`kiss.agents.sorcar.time_left.split` finds it: "Time left:
    <low>-<high> min, most likely <best> min." with the numbers the SEA
    corrected (the agent's own, echoed in brackets, are not shown), or
    "Time left: unknown.".

    Args:
        answer: The agent's answer (HTML).
        asked_at: The instant the question was asked at, as the SEA's
            prompt named it (epoch seconds): the "now" the estimate
            counts from.

    Returns:
        ``(content, (low_at, best_at, high_at))``.  Without the sentence
        at its end, ``content`` is *answer* unchanged and the times are
        three zeros.  With it, ``content`` is *answer* without that
        sentence and the times are the earliest, most likely and latest
        finish as ``time.time()`` values; three zeros when the sentence
        states no estimate ("unknown", or numbers that are none).
    """
    read = time_left.split(answer)
    if read.estimate is None:
        return read.content, _NO_ESTIMATE
    low_s, best_s, high_s = read.estimate
    return read.content, (asked_at + low_s, asked_at + best_s, asked_at + high_s)


class TaskUpdateRunner:
    """Keeps one :class:`TaskUpdate` per task and schedules the agent runs.

    Making one loads the ``/eta`` script, so the script every update of
    this process runs is the one on disk when its daemon started; a
    script that does not load then is the one on disk at the first
    update it loads for.

    Args:
        run_sea: Runs the agent for ``(parent_agent, task_id,
            asked_at, stop_event, awaited)`` and returns ``(answer, cost)``;
            :func:`run_task_update_sea` by default.  A run that raises
            reports its cost as the exception's ``task_update_cost`` (0
            when it has none).
        on_update: Notify the history views after an update is recorded.
    """

    def __init__(
        self,
        run_sea: TaskUpdateSeaRunner = run_task_update_sea,
        on_update: Callable[[], None] | None = None,
    ) -> None:
        self._run_sea = run_sea
        self._on_update = on_update
        self._updates: dict[str, TaskUpdate] = {}
        # ``time.time()`` of the last word of each page that it has the
        # task's chat on its screen (:meth:`seen`), by task id and page.
        self._seen: dict[str, dict[str, float]] = {}
        self._lock = threading.Lock()
        # A script that does not load now is loaded by the first update
        # that needs it, which reports what is wrong with it.
        with contextlib.suppress(SeaError):
            load_bundled_sea("eta")

    def poll(
        self, task_id: str, parent_agent: Any, force: bool = False, start: bool = True,
    ) -> TaskUpdate:
        """Return the update for *task_id*, starting a run when one is due.

        A run is due while none has ended yet (a task's first poll runs
        its first update), once the last one's answer is no longer
        fresh (:attr:`TaskUpdate.due_at`: after the time the task had
        run by then, and after the task's interval at most,
        :meth:`_interval`: five minutes while a page has its chat on
        screen, half an hour otherwise), or when *force* is set (the
        panel's refresh button, or the user putting the chat on screen
        in the place of another); a run already in flight is never
        doubled.  Somebody waits for a first and for a forced run; any
        other one is unhurried (:data:`UNHURRIED_SPEED`).
        None starts for a task that is not running by
        now: one that ended, or was stopped and released, since the
        caller looked (:func:`_run_stop_event`).

        Idle updates are pruned first, the polled one included: it is
        then made anew, as on its first poll.

        Args:
            task_id: The running task's persisted id.
            parent_agent: The running task's agent (the run's parent).
            force: Start a run now even if the update is fresh.
            start: Whether this poll may start a run at all: not that
                of a page saying that the chat has left its screen.

        Returns:
            A snapshot of the task's update state.
        """
        now = time.time()
        stop_event = _live_run_event(task_id) if start else None
        with self._lock:
            self._prune(now)
            upd = self._updates.setdefault(task_id, TaskUpdate())
            upd.polled_at = now
            upd.interval = self._interval(task_id, now)
            if stop_event is not None and (force or now >= upd.due_at) and not upd.running:
                # ``running`` is set only once the thread exists (a
                # failed ``start()`` under thread exhaustion would
                # otherwise pin the update on "running" for good);
                # ``_run``'s finishing write waits for this lock, so
                # it cannot be overtaken.
                threading.Thread(
                    target=self._run,
                    args=(task_id, parent_agent, stop_event, force or not upd.finished_at),
                    name=f"task-update-{task_id[:8]}",
                    daemon=True,
                ).start()
                upd.running = True
            return dataclasses.replace(upd)

    def kept(self, task_id: str) -> TaskUpdate | None:
        """Return the update *task_id* has, starting no run.

        This is what the panel is told of a task whose run is over:
        nothing more is run for it, so what it has stays fresh as it
        does with its chat on no screen, whatever page showed it last.

        Args:
            task_id: The task's persisted id.

        Returns:
            A snapshot of the task's update state, ``None`` when the
            task has none.
        """
        with self._lock:
            upd = self._updates.get(task_id)
            if upd is None:
                return None
            return dataclasses.replace(upd, interval=UPDATE_INTERVAL_S)

    def seen(self, task_id: str, viewer: str, visible: bool) -> None:
        """Record the word of page *viewer* that it has the chat of *task_id* on its screen, or not.

        While the word of any page holds, the task's update is written
        anew every :data:`VISIBLE_UPDATE_INTERVAL_S` at the latest
        instead of every :data:`UPDATE_INTERVAL_S` (:meth:`_interval`);
        the poll that follows the word finds an older update due at
        once.  A word
        holds for :data:`VISIBLE_LEASE_S`: a page repeats it while it
        shows the chat, so one that goes away without saying so (a
        crash, a lost connection) leaves the chat unseen once its last
        word has run out.  A page that says the chat left its screen
        ends its own word at once, and no other page's: the chat is
        unseen when no page's word holds.

        Args:
            task_id: The running task's persisted id.
            viewer: The page, by a name that no other page has.
            visible: Whether the page has the task's chat on its screen.
        """
        with self._lock:
            viewers = self._seen.setdefault(task_id, {})
            if visible:
                viewers[viewer] = time.time()
            else:
                viewers.pop(viewer, None)
            if not viewers:
                del self._seen[task_id]

    def _interval(self, task_id: str, now: float) -> float:
        """Return the longest an update of *task_id* stays fresh at *now*.

        The one place that decides between the two intervals:
        :data:`VISIBLE_UPDATE_INTERVAL_S` while a page's word that it
        shows the task's chat holds (:meth:`seen`), else
        :data:`UPDATE_INTERVAL_S`.
        """
        words = self._seen.get(task_id, {}).values()
        visible = any(now - at < VISIBLE_LEASE_S for at in words)
        return VISIBLE_UPDATE_INTERVAL_S if visible else UPDATE_INTERVAL_S

    def _prune(self, now: float) -> None:
        """Drop idle updates nobody polled for :data:`_PRUNE_AFTER_S`, and words that ran out."""
        stale = [
            tid for tid, upd in self._updates.items()
            if not upd.running and now - upd.polled_at >= _PRUNE_AFTER_S
        ]
        for tid in stale:
            del self._updates[tid]
        for tid, viewers in list(self._seen.items()):
            held = {v: at for v, at in viewers.items() if now - at < VISIBLE_LEASE_S}
            if held:
                self._seen[tid] = held
            else:
                del self._seen[tid]

    def _run(
        self, task_id: str, parent_agent: Any, stop_event: threading.Event, awaited: bool,
    ) -> None:
        """Thread body: run the agent and record its answer and its estimate."""
        text, cost, error = "", 0.0, ""
        eta = _NO_ESTIMATE
        # A run that fails is not tried again any sooner than a late one.
        fresh_s = eta_aging.LONGEST_FRESH_S
        # One clock for the question and its answer: the instant the SEA's
        # prompt names is the one the published times count from.
        asked_at = instant(time.time())
        try:
            if stop_event.is_set():
                # Stopped since the poll that started this thread:
                # nothing of the task is read and no child is made.
                raise KeyboardInterrupt
            answer, cost = self._run_sea(parent_agent, task_id, asked_at, stop_event, awaited)
            text, eta = _split_estimate(answer, asked_at)
            fresh_s = eta_aging.fresh_for(asked_at - task_start_ms(task_id) / 1000.0)
        except KeyboardInterrupt as exc:
            # The task (or this update alone) was stopped while the update
            # ran: the child's stop event observes the task's and ends with it.
            error = "The task was stopped before this update finished."
            cost = getattr(exc, "task_update_cost", 0.0)
        except BaseException as exc:
            # ``BaseException``: a cancelled asyncio call or a
            # ``SystemExit`` is a failed update too, not one recorded
            # below without an error; the thread ends here either way.
            error = f"{type(exc).__name__}: {exc}"
            cost = getattr(exc, "task_update_cost", 0.0)
            log.warning("task update for %s failed", task_id, exc_info=True)
        finally:
            # In a ``finally``: an update pinned on ``running`` would
            # never be restarted by ``poll`` nor pruned.
            with self._lock:
                upd = self._updates.setdefault(task_id, TaskUpdate())
                # An answer that is empty, or nothing but its time-left
                # sentence, reports nothing new: the last report stays
                # (the panel shows no estimate without one).
                if text:
                    upd.text = text
                if not error:
                    # A run that answered replaces the estimate even when
                    # its answer has none: an older one would contradict it.
                    upd.eta_low_at, upd.eta_at, upd.eta_high_at = eta
                    upd.eta_asked_at = asked_at if upd.eta_at else 0.0
                upd.error = error
                upd.cost = cost
                upd.running = False
                upd.finished_at = time.time()
                upd.fresh_s = fresh_s
            if self._on_update is not None:
                try:
                    self._on_update()
                except Exception:
                    log.warning("Could not notify history of update for %s", task_id, exc_info=True)
