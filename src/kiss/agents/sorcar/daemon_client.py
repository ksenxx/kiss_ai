# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Synchronous client for running tasks on the ``kiss-web`` daemon.

This module is the client half of the daemon's Python API: it speaks
the daemon's JSON command protocol over its local WSS endpoint (found
through the endpoint file, see :mod:`kiss.agents.sorcar.local_endpoint`)
and blocks until the submitted task finishes.  It lives in the
sorcar layer — not in ``kiss.server`` — because sorcar-layer code
(the ``run_agent`` dispatch tool in
:mod:`kiss.agents.sorcar.agent_dispatch` and the cron scheduler in
:mod:`kiss.agents.sorcar.cron_agent`) submits tasks back to the
daemon, and the layering invariant forbids sorcar code from importing
``kiss.server`` (see ``kiss.tests.agents.sorcar.test_layering_invariants``).
The public API surface is unchanged: :mod:`kiss.server.sorcar`
re-exports :func:`run` and :class:`TaskResult`, so
``kiss.server.sorcar.run(...)`` keeps working for external callers.

A connection the daemon drops while the task runs is re-established
with backoff and the run resumed from the daemon's replay of its tab
(:func:`run`'s ``reconnect_seconds``), so a running task is not reported
finished.  The outcomes of a run — its :class:`TaskResult`, a timeout,
a confirmed or unconfirmed stop, a refused run, a connection lost for
good — are listed in :func:`run`'s docstring.

Depends only on ``websockets`` and the sorcar/core layers.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection

from kiss.agents.sorcar import local_endpoint
from kiss.agents.sorcar.sea_apply import SETTING_FIELDS
from kiss.agents.sorcar.sea_files import installed_sea, is_sea_filename, sea_stem
from kiss.agents.sorcar.sea_settings import expand_user
from kiss.core import tool_interrupt
from kiss.core.printer import event_cost

logger = logging.getLogger(__name__)

CRON_JOB_ENV = "KISS_CRON_JOB"
"""Environment variable that marks the processes of a cron command job.

The scheduler sets it to ``1`` in the environment of the command it
starts (:func:`kiss.agents.sorcar.cron_agent._run_command_job`), so
every process of that command inherits it.  :func:`run` reads it when
its *cron_job* argument is left out: a task that a scheduled script
starts is then a cron row without the script saying so.  Whatever that
argument says, :func:`run` tells the daemon that nobody sent the task
(wire field ``noUser``): no signed-in person started what the scheduler
did, the tasks of a messaging channel's scheduled tick included, so the
daemon records such a task without a user instead of as the owner's.
"""

_MAX_LINE_BYTES = 64 * 1024 * 1024
"""Largest daemon event frame the client accepts.

The daemon emits large single JSON events (e.g. ``system_prompt``
carrying the full SYSTEM.md), so this MUST match the daemon-side frame
limit (``web_server._MAX_LINE_BYTES``, 64 MiB).  A frame over the cap
closes the connection with code 1009, which :func:`run` reports as a
:class:`ConnectionLostError` (see :func:`_closed_error`) instead of
silently misreporting a possibly terminal ``result`` event.
"""

_STOP_CONFIRM_GRACE_SECONDS = 20.0
"""Bounded wait for a stopped task's terminal status.

A ``stop_on_timeout`` timeout or a *cancel* sends the daemon a
``stop`` and then KEEPS READING until the task's terminal ``status
running=false`` confirms it is dead, before the ``TimeoutError`` or
:class:`CancelledError` is raised.  Without the confirmation the
caller would report the task stopped while it might still be running
on the daemon (a channel sub-task still holding its workspace).  The
daemon's stop path force-interrupts a non-cooperating task after
~1 s, so confirmation normally arrives quickly; this grace bounds the
wait against a wedged daemon, after which
:class:`StopUnconfirmedTimeoutError` (or a ``CancelledError`` with
``confirmed=False``) is raised and the stop stays best-effort.
"""


class StopUnconfirmedTimeoutError(TimeoutError):
    """Timeout whose ``stop_on_timeout`` stop was sent but never confirmed.

    Raised by :func:`run` instead of the plain :class:`TimeoutError`
    when the :data:`_STOP_CONFIRM_GRACE_SECONDS` wait for the stopped
    task's terminal ``status running=false`` expires without an
    answer: the ``stop`` was sent, but the daemon never confirmed the
    task is dead, so the stop stays best-effort and the task may still
    be running (and spending) on the daemon.  Raised even when a
    SUCCESSFUL ``result`` event was received — the result is emitted
    before the daemon's persistence/auto-commit/cleanup stages, so
    without the terminal status the task may still be touching the
    workspace.  Callers that report the timeout onward — the
    ``run_agent`` dispatch — must not claim the task was stopped.

    Attributes:
        result: The task's :class:`TaskResult` with the spend reported
            so far (its ``usage_info`` / ``result`` events), all-zero
            when none arrived.  The task may still be spending on the
            daemon, but what it already reported is charged to the
            caller like every other abort of :func:`run`.
    """

    def __init__(self, message: str, result: TaskResult) -> None:
        super().__init__(message)
        self.result = result


class CancelledError(Exception):
    """The caller's *cancel* event was set while :func:`run` waited.

    The task is stopped exactly like a ``stop_on_timeout`` timeout: the
    ``stop`` is sent and the read loop keeps going (bounded by
    :data:`_STOP_CONFIRM_GRACE_SECONDS`) until the task's terminal
    ``status running=false`` proves it is dead.  Not a
    :class:`TimeoutError`: the task did not outlive a deadline, the
    caller asked for it to go.

    Attributes:
        result: The task's :class:`TaskResult` with the spend reported
            so far (all-zero when no ``result`` event arrived).
        confirmed: ``True`` when the terminal status arrived; ``False``
            when the grace expired first, so the stop stays best-effort
            and the task may still be running on the daemon.
    """

    def __init__(self, message: str, result: TaskResult, confirmed: bool) -> None:
        super().__init__(message)
        self.result = result
        self.confirmed = confirmed


class ConnectionLostError(ConnectionError):
    """The daemon connection failed after the ``run`` was sent.

    Raised by :func:`run` when the daemon closes the connection (or
    sends a frame over :data:`_MAX_LINE_BYTES`) while the task runs, or
    when a stop cannot be written on the broken connection: the task
    may still be running (and spending) on the daemon.  A failure
    before the ``run`` went out, when no task can exist, is a plain
    :class:`ConnectionError`.  Like every such abort of :func:`run` it
    carries a ``task_result`` attribute with the spend reported so far,
    and a ``lost_run`` (:class:`LostRun`) by which :func:`outcome_of`
    asks the daemon later how the run ended.
    """


class RunRefusedError(Exception):
    """The daemon turned the ``run`` down, so no task was started.

    Raised by :func:`run` when the daemon answers the ``run`` command
    with an ``error`` event of ``code: "prompt_refused"`` (the
    daemon's ``_refuse_run``: a self-update being installed is the
    case an API client can hit).  The message is the daemon's own
    text.  Nothing ran and nothing was spent, so the wait ends at once
    instead of lasting the whole *timeout* (forever with
    ``timeout=None``), and no ``stop`` is cascaded to the tab.
    """


class StoppedOnTimeoutError(TimeoutError):
    """Timeout whose ``stop_on_timeout`` stop the daemon confirmed.

    Raised by :func:`run` when the timed-out task was stopped and its
    terminal ``status running=false`` arrived.  :attr:`result` is the
    stopped task's final ``result`` event parsed into a
    :class:`TaskResult` (the daemon's failure result still carries the
    ``cost`` / ``tokens`` / ``steps`` spent before the stop), so callers
    can charge that spend to whoever dispatched the task.  It is a
    plain :class:`TimeoutError` to every ``except TimeoutError``.

    Attributes:
        result: The stopped task's :class:`TaskResult`; all-zero spend
            when no ``result`` event arrived before the terminal status.
    """

    def __init__(self, message: str, result: TaskResult) -> None:
        """Build the error.

        Args:
            message: The timeout message.
            result: The stopped task's :class:`TaskResult`.
        """
        super().__init__(message)
        self.result = result


# Aborts of :func:`run` that cascade no ``stop`` to the dispatched task:
# a timeout's contract is "the task keeps running" (a stop-on-timeout
# or cancel already sent its stop inside the read loop), and a refused
# run started no task at all.
_NO_STOP_CASCADE = (TimeoutError, CancelledError, RunRefusedError)

_TOOL_CALL_WAKE_SECONDS = 0.5
"""Socket read wake-up interval while :func:`run` serves a tool call or a *cancel* event.

The ``run_agent`` tool's panel has a Stop button; the wait polls the
tool call's interrupt on every wake (``tool_interrupt.raise_if_interrupted``),
so this bounds how long that button takes to act.  A ``run_agent`` job
thread is not a tool call but watches its *cancel* event on every wake,
so this also bounds how long an ``agent_job`` kill takes to act.
"""

_RECONNECT_FIRST_BACKOFF_SECONDS = 1.0
_RECONNECT_MAX_BACKOFF_SECONDS = 30.0
"""Pause before the second reconnect attempt, and the longest pause between attempts.

When the daemon drops the connection of a running task, :func:`run`
reconnects at once, then after 1 s, 2 s, 4 s, ... up to 30 s between
attempts (see :meth:`_Inbox.reconnect`) for the window its
``reconnect_seconds`` argument allows.
"""

_NO_DEADLINE_WAKE_SECONDS = 10.0
"""Socket read wake-up interval for a ``timeout=None`` wait.

A thread's injected async exception — the ``KeyboardInterrupt`` the
daemon injects when the CALLING task is stopped while blocked in
:func:`run`'s event wait — is delivered between bytecode instructions
only, never inside a blocking C-level ``recv``.  An unbounded blocking
read on a silent daemon would therefore starve the stop cascade in
:func:`run`'s ``finally`` block forever.  With no deadline the socket
read instead times out and retries at this interval, giving Python a
chance to deliver the pending exception.
"""


@dataclass(frozen=True)
class TaskResult:
    """Final outcome of one synchronous daemon task run.

    Attributes:
        text: Human-readable result summary produced by the agent.
        success: Whether the agent reported the task as successful.
        cost: Budget consumed by the task in USD.
        tokens: Total LLM tokens consumed by the task.
        steps: Total agent steps taken by the task.
        chat_id: The daemon chat session id the task ran on.  Pass it
            back as the ``chat_id`` argument of :func:`run` to
            continue the chat, or use it to inspect the chat later;
            ``""`` when the run ended before the daemon assigned one.
        task_id: The daemon's persisted ``task_history`` row id of the
            run; ``""`` when the run ended before a row was allocated
            (e.g. the daemon had no model configured).
        settings: The run's ``task_settings`` event payload (its
            effective model, work directory, budget, SEA, kind,
            tool profile, timeout, inherited and overridden values; see
            :mod:`kiss.agents.sorcar.run_config`); empty when the run
            ended before the daemon emitted it.
        reconnects: How many times the client lost its daemon
            connection mid-run and reconnected (the ``reconnect_seconds``
            argument of :func:`run`); 0 for an uninterrupted wait.
        tasks: The run's tasks one by one, when its spend reports
            named their rows (the ``<task>`` blocks of a prompt run one
            after the other, each with its own row): a
            :class:`TaskResult` each, of that task's ``task_id``,
            ``settings`` and spend alone (``text`` and ``success`` are
            the run's only).  This result's spend is their sum.  Empty
            when no report named a row: the run's one task,
            ``task_id``, spent it all.
    """

    text: str
    success: bool
    cost: float
    tokens: int
    steps: int
    chat_id: str = ""
    task_id: str = ""
    settings: dict[str, Any] = field(default_factory=dict)
    reconnects: int = 0
    tasks: tuple[TaskResult, ...] = ()


def _net_totals(event: dict[str, Any], charged: dict[str, Any]) -> dict[str, Any]:
    """Return *event*'s task totals minus spend already charged elsewhere.

    A side channel's spend that lands after the task's row was saved is
    banked directly on the task's still-running ancestor — the task
    that is waiting on this run — and the task's new totals are
    broadcast with the banked delta in ``ancestor_charged`` (see
    :func:`kiss.server.task_update.charge_side_channel_usage`).  The
    waiting caller must not fold that delta a second time, in this
    event or in any later one (a merge agent's totals include it too),
    so each delta is added to *charged* and subtracted from every
    totals event from then on.  A delta under a ``charge_key`` is
    added once: a retried keyed charge publishes its event again
    (``task_update._charge_locked``).

    Args:
        event: A ``result`` or ``usage_info`` event carrying ``cost``.
        charged: Running ``{"cost", "tokens", "steps"}`` sums of the
            deltas of *event*'s task already charged elsewhere, and
            under ``"keys"`` the ``(taskId, charge_key)`` pairs added;
            updated in place.

    Returns:
        A totals dict with ``cost`` / ``total_tokens`` / ``step_count``.
    """
    delta = event.get("ancestor_charged")
    key = event.get("charge_key")
    if isinstance(delta, dict) and isinstance(key, str) and key:
        keys: set[tuple[Any, str]] = charged.setdefault("keys", set())
        if (event.get("taskId"), key) in keys:
            delta = None
        else:
            keys.add((event.get("taskId"), key))
    if isinstance(delta, dict):
        charged["cost"] += event_cost(delta) or 0.0
        charged["tokens"] += int(delta.get("tokens", 0) or 0)
        charged["steps"] += int(delta.get("steps", 0) or 0)
    steps = event.get("step_count", event.get("total_steps", 0))
    return {
        "cost": (event_cost(event) or 0.0) - charged["cost"],
        "total_tokens": int(event.get("total_tokens", 0) or 0) - charged["tokens"],
        "step_count": int(steps or 0) - charged["steps"],
    }


def _to_task_result(
    event: dict[str, Any] | None,
    chat_id: str = "",
    task_id: str = "",
    totals: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    reconnects: int = 0,
    tasks: tuple[TaskResult, ...] = (),
) -> TaskResult:
    """Convert the final daemon ``result`` event into a :class:`TaskResult`.

    Args:
        event: The last ``result`` event received for the task's tab,
            or ``None`` when the task ended without one.
        chat_id: The daemon chat session id observed on the run's
            ``clear`` event (``""`` when none was seen).
        task_id: The persisted ``task_history`` row id observed on the
            run's event stream (``""`` when none was seen).
        totals: The latest task totals (see :func:`_net_totals`)
            received for the task's tab; defaults to *event*'s.
            The spend comes from here because the task's totals can
            grow after its ``result``: the pre-run
            classifier's spend is folded in only after the agent
            emitted its result, and announced by a later
            ``usage_info``.
        settings: The ``settings`` payload of the run's
            ``task_settings`` event, or ``None`` when none was seen.
        reconnects: How many times the run's connection was lost and
            re-established (see :meth:`_Inbox.reconnect`).
        tasks: The run's tasks one by one (:attr:`TaskResult.tasks`).

    Returns:
        The parsed :class:`TaskResult`.  The daemon enriches ``result``
        events with ``success`` / ``summary`` fields parsed from the
        agent's YAML result; ``summary`` is preferred over the raw
        ``text`` when present.
    """
    spend = totals if totals is not None else event or {}
    steps = spend.get("step_count", 0)
    return TaskResult(
        text=str((event or {}).get("summary") or (event or {}).get("text") or ""),
        success=bool((event or {}).get("success", False)),
        cost=event_cost(spend) or 0.0,
        tokens=int(spend.get("total_tokens", 0) or 0),
        steps=int(steps or 0),
        chat_id=chat_id,
        task_id=task_id,
        settings=dict(settings or {}),
        reconnects=reconnects,
        tasks=tasks,
    )


@dataclass
class _Observed:
    """What a run's event stream has reported so far (the state of :func:`run`'s wait).

    Attributes:
        chat_id: The chat session id: the one requested, then the one
            the run's ``clear`` event names.
        task_id: The persisted ``task_history`` row id the stream
            named, or ``""``.
        run_token: The client-minted token the ``run`` carries as
            ``taskId``: the one name the daemon knows the run by before
            its history row exists (``client_run_token``).  The daemon
            echoes it on the run's status events and on the ``result``
            of a run that never started; it is no row id.
        result: The last ``result`` event for the task's tab, or
            ``None``; a replayed transcript starts it over
            (:meth:`_Inbox.absorb_replay`).
        settings: The ``settings`` payload of the run's
            ``task_settings`` event, or ``None``.
        announced: Whether the daemon announced a task of the run by its
            row (a ``task_settings`` naming it): it then names the task
            of every spend report.
        totals: The latest spend totals (:func:`_net_totals`) of each
            task of the run, by its row id: the ``<task>`` blocks of a
            prompt run one after the other, each with its own counters
            and row.  Under ``""``, those of a report that names no
            row, and every report of a run no task of which was
            :attr:`announced` (one task, whatever its reports name).
        task_settings: The ``settings`` payload of each task the daemon
            announced, by its row id.
        reconnects: How many times the run's connection was lost and
            re-established (:meth:`_Inbox.reconnect`).
        ended: Whether :func:`run` accepted a terminal status as the
            task's end: its thread exited on the daemon.
    """

    chat_id: str = ""
    task_id: str = ""
    run_token: str = ""
    result: dict[str, Any] | None = None
    settings: dict[str, Any] | None = None
    announced: bool = False
    totals: dict[str, dict[str, Any]] = field(default_factory=dict)
    task_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    reconnects: int = 0
    ended: bool = False

    def task_result(self) -> TaskResult:
        """Return the :class:`TaskResult` of what was observed (:func:`_to_task_result`).

        Its spend is the sum of the run's tasks'.  The reports that
        name no row count only while no row has reported: after one,
        such a report is a failure before the next task had its row,
        and carries the counters that task started from, or the last
        task's again.

        Its ``tasks`` are the tasks that reported under their rows, each
        with its own spend and settings (the run's latest for a task
        never announced), and the run's current task with no spend
        when it is none of them: the run was cut in it before its
        first report.
        """
        named = {task: spend for task, spend in self.totals.items() if task}
        if named:
            named.setdefault(self.task_id, {"cost": 0.0, "total_tokens": 0, "step_count": 0})
        spends = [*named.values()] or [*self.totals.values()]
        totals = {
            name: sum(spend[name] for spend in spends)
            for name in ("cost", "total_tokens", "step_count")
        }
        tasks = tuple(
            _to_task_result(
                None, self.chat_id, task, spend, self.task_settings.get(task, self.settings),
            )
            for task, spend in named.items()
        )
        return _to_task_result(
            self.result, self.chat_id, self.task_id, totals if spends else None, self.settings,
            self.reconnects, tasks,
        )

    def absorb(self, event: dict[str, Any], charged: dict[str, dict[str, Any]]) -> None:
        """Fold one event of the run's tab into what was observed.

        Shared by the live stream and a replayed transcript
        (:meth:`_Inbox.absorb_replay`), which repeats events the live
        stream already delivered: a replay starts its task's *charged*
        over, so folding every replayed event again yields the same totals.

        Args:
            event: A display event of the run's tab (``clear``,
                ``usage_info``, ``result``, ``task_settings``, ...).
            charged: The :func:`_net_totals` sums of spend already
                charged elsewhere, of each task of the run (keyed as
                :attr:`totals`); updated in place.
        """
        etype = event.get("type")
        task = str(event.get("taskId") or "")
        if task == self.run_token:
            task = ""
        if etype == "clear":
            self.chat_id = str(event.get("chat_id", "") or "") or self.chat_id
        elif etype != "status" and task and task not in self.totals:
            # Not a task that reported its spend already: a late charge
            # of an earlier one would name it as the run's current task.
            self.task_id = task
        if etype in ("result", "usage_info") and "cost" in event:
            spender = task if self.announced else ""
            sums = charged.setdefault(spender, {"cost": 0.0, "tokens": 0, "steps": 0})
            self.totals[spender] = _net_totals(event, sums)
        if etype == "result":
            self.result = event
        elif etype == "task_settings" and isinstance(event.get("settings"), dict):
            self.settings = event["settings"]
            self.announced = self.announced or bool(task)
            if task:
                self.task_settings[task] = event["settings"]


@dataclass(frozen=True)
class LostRun:
    """A run whose wait ended while it may still be running (:func:`outcome_of` asks after it).

    Every abort of :func:`run` after its connection was made carries
    one as its ``lost_run`` attribute.

    Attributes:
        tab_id: The run's tab.
        seen: What the run had reported when the wait ended; its chat
            and its last row (its token while it saw none) name the run
            to the daemon.
        charged: The :func:`_net_totals` sums of each of its tasks by then.
        endpoint_file: The endpoint file of the daemon the run was sent
            to (``None``: the default one).
    """

    tab_id: str
    seen: _Observed
    charged: dict[str, dict[str, Any]]
    endpoint_file: Path | None


def resolve_sea_path(sea_path: str | None) -> str:
    """Validate a client-supplied SEA path and resolve it.

    Client-side counterpart of the daemon's
    ``kiss.agents.sorcar.sea_apply.apply_sea``: the path is
    resolved against the CLIENT's working directory (the daemon may run
    with a different one) and validated eagerly so a bad value fails
    fast, before any daemon connection is made.

    Args:
        sea_path: Path string of a SEA file (a Python file defining a
            ``BaseSea`` subclass), or ``None``/empty for no SEA.

    Returns:
        The absolute path as a string, or ``""`` when *sea_path* is
        ``None`` or empty.  Of a path that names no file, the file the
        SEA is installed as
        (:func:`~kiss.agents.sorcar.sea_files.installed_sea`): a path
        saved while the SEA's source was installed finds its bytecode.

    Raises:
        ValueError: When *sea_path* is neither ``None`` nor a string,
            is not a supported Python module, or does not exist.
    """
    if sea_path is None or sea_path == "":
        return ""
    if not isinstance(sea_path, str):
        raise ValueError(
            "sea_path must be a string path to a Python file, got "
            f"{type(sea_path).__name__}: {sea_path!r}"
        )
    path = Path(expand_user(sea_path)).resolve()
    # Quote the path literally rather than via repr(): repr doubles every
    # backslash of a Windows path, which misleads the reader.
    if not is_sea_filename(path):
        raise ValueError(
            f"SEA '{path}' is not a Python (.py) file, bytecode (.pyc) or compatible extension"
        )
    installed = path if path.is_file() else installed_sea(path.with_name(sea_stem(path) + ".py"))
    if not installed.is_file():
        raise ValueError(f"SEA '{path}' does not exist")
    return str(installed)


def _oversize_error_text(exc: ConnectionClosed) -> str:
    """Return the error text of a close over a too-big daemon frame, or ``""``.

    A close this client itself initiated with code 1009 (message too
    big) means the daemon sent a frame over :data:`_MAX_LINE_BYTES`
    (read at call time: tests shrink it), whether or not the ``run``
    command was sent yet.
    """
    if exc.sent is not None and exc.sent.code == 1009:
        return (
            "The sorcar daemon sent an event frame larger "
            f"than the {_MAX_LINE_BYTES}-byte client limit"
        )
    return ""


def _closed_error(exc: ConnectionClosed, reconnects: int = 0) -> ConnectionLostError:
    """Translate a daemon connection closed while the task ran into the client's error.

    A too-big frame is named (:func:`_oversize_error_text`); any other
    close means the daemon went away before the task finished.

    Args:
        exc: The close the connection's reader hit.
        reconnects: How many times the run's connection had already
            been re-established (:meth:`_Inbox.reconnect`); named in
            the error when non-zero.
    """
    text = (
        _oversize_error_text(exc)
        or "The sorcar daemon closed the connection before the task finished"
    )
    if reconnects:
        text += f" (after {reconnects} reconnect(s))"
    return ConnectionLostError(text)


def _resumable(seen: _Observed, reconnect_seconds: float) -> bool:
    """Whether a lost connection may be re-established and the run resumed.

    Only with a reconnect window (*reconnect_seconds* > 0) and a run the
    daemon can find again: a ``resumeSession`` must name the run's chat
    or task, as the daemon ignores one naming neither
    (``commands._cmd_resume_session``) and a blind reconnect would miss
    a ``result`` published while the client was away.  The daemon names
    the chat (the ``clear`` of its ``run`` handler) before the task's
    ``running=true``, so a started task is resumable.

    Args:
        seen: What the run reported so far.
        reconnect_seconds: :func:`run`'s reconnect window.
    """
    return reconnect_seconds > 0 and bool(seen.chat_id or seen.task_id)


def _close_quietly(ws: ClientConnection) -> None:
    """Close *ws*, ignoring every error (the connection may already be gone)."""
    try:
        ws.close()
    except Exception:
        pass


def _wait_interruptible(seconds: float, cancel: threading.Event | None = None) -> None:
    """Sleep *seconds*, honouring the calling tool call's Stop on every wake.

    Waking every :data:`_TOOL_CALL_WAKE_SECONDS` to call
    :func:`tool_interrupt.raise_if_interrupted` keeps a reconnect wait
    as responsive to the ``run_agent`` panel's Stop button as the
    event wait of :func:`run` is.  A *cancel* event (an ``agent_job``
    kill of the ``run_agent`` job thread, which is no tool call) ends
    the sleep the moment it is set.
    """
    waiter = cancel if cancel is not None else threading.Event()
    end = time.monotonic() + seconds
    while True:
        tool_interrupt.raise_if_interrupted()
        left = end - time.monotonic()
        if left <= 0 or waiter.is_set():
            return
        tool_interrupt.call_without_injection(waiter.wait, min(left, _TOOL_CALL_WAKE_SECONDS))


def _read_frames(ws: ClientConnection) -> queue.SimpleQueue[str | bytes | BaseException]:
    """Start the helper thread reading *ws* and return the queue it fills.

    The thread queues every frame, then the error that ended the
    reading (a ``ConnectionClosed`` once the connection is gone), and
    exits; each connection gets its own queue, so a replaced
    connection's reader cannot be mistaken for the current one's.
    """
    frames: queue.SimpleQueue[str | bytes | BaseException] = queue.SimpleQueue()
    reader = threading.Thread(
        target=_pump_frames, args=(ws, frames), name="sorcar-local-recv", daemon=True,
    )
    tool_interrupt.call_without_injection(reader.start)
    return frames


def _pump_frames(
    ws: ClientConnection, frames: queue.SimpleQueue[str | bytes | BaseException],
) -> None:
    """Queue every frame of *ws* into *frames*, then the error that ended the reading.

    The frames of a burst that the daemon sent as one
    (:func:`local_endpoint.bundle_frame`) are queued one by one.
    """
    while True:
        try:
            frame = ws.recv()
        except BaseException as exc:  # re-raised on the task thread
            frames.put(exc)
            return
        for one in local_endpoint.bundle_frames(frame):
            frames.put(one)


class _Inbox:
    """The daemon connection of a run: its incoming frames, read on a helper thread.

    The daemon stops a task by injecting ``KeyboardInterrupt`` into its
    thread, and CPython can raise it right after a ``with lock:``
    acquire returns, before the block's cleanup is armed.  Landing in
    ``ws.recv()``, it left the websockets frame-assembler mutex held, so
    the ``ws.close()`` in :func:`run`'s ``finally``, which takes the
    same mutex, never returned.  Only this helper thread, which nothing
    interrupts, calls ``ws.recv()``; the task thread waits on a
    ``queue.SimpleQueue``, whose ``get`` takes no Python-level lock.
    The queue is unbounded (no read flow control), which the local
    daemon's event stream does not need.

    The inbox owns the connection (:attr:`ws`).  When the daemon drops
    it while the task runs, :meth:`reconnect` opens a new one to the
    same endpoint and asks the daemon to replay the run's tab, so
    :func:`run` goes on waiting where it was instead of reporting the
    task over (its ``reconnect_seconds`` argument).  Until that
    replay's ``replayDone`` arrives (:meth:`replay_done`), a terminal
    status is held back in :attr:`pending_end`: the ``result`` it
    confirms may be in the transcript still to come.  The reconnect
    window opens at the first drop and closes with that ``replayDone``:
    a connection that dies in between is one more failed attempt of the
    same window, and one that stays silent (the daemon never replays
    the run) spends it as well (:meth:`replay_due_within`).

    The tab is on every surface, so once the run is over another client
    can start a run in it, whose events reach this connection as the
    tab's.  They are not this run's: while a replay is due, what the
    run itself reported is kept apart from the tab's live events
    (:meth:`absorb_live`), and it alone counts when the daemon's
    ``replayDone`` says the run was over (:meth:`replay_done`).

    Attributes:
        ws: The current connection.
        replay_id: The id of the replay the daemon owes this
            connection after a reconnect; ``""`` when none is due.
        alive: Whether the daemon reported the task running since the
            last reconnect (the replay's ``status running=true``, or a
            live one).
        pending_end: A ``status running=false`` of the run's tab
            received while a replay was due, or ``None``.
    """

    def __init__(self, ws: ClientConnection, endpoint_file: Path | None, tab_id: str) -> None:
        """Start reading *ws*; the reader ends when the connection closes.

        Args:
            ws: The authenticated daemon connection the ``run`` goes out on.
            endpoint_file: The endpoint file a reconnect reads (``None``
                for the default).
            tab_id: The run's synthetic tab id (the tab a reconnect resumes).
        """
        self.ws = ws
        self.replay_id = ""
        self.alive = False
        self.pending_end: dict[str, Any] | None = None
        # While a replay is due: what the run had reported when its
        # connection dropped and its totals' charged sums, plus the
        # transcripts replayed since (``None``: nothing came yet).
        self._own: tuple[_Observed, dict[str, dict[str, Any]]] | None = None
        self._endpoint_file = endpoint_file
        self._tab_id = tab_id
        self._frames = _read_frames(ws)
        # A big frame of the daemon's comes as parts (``local_endpoint.frame_parts``),
        # a transcript as slices (``local_endpoint.Transcript``).
        self._joiner = local_endpoint.FrameJoiner()
        # The open reconnect window (see :meth:`reconnect`): its deadline
        # (``None`` when none is open), its length, and the pause before
        # and the count of its attempts so far.
        self._give_up_at: float | None = None
        self._window = 0.0
        self._backoff = _RECONNECT_FIRST_BACKOFF_SECONDS
        self._attempts = 0

    def recv_event(self, timeout: float) -> Any | None:
        """Return the next whole event, or ``None`` when the frame completed no event.

        A ``part`` frame (joined by :class:`local_endpoint.FrameJoiner`
        until its last part), a ``slice`` of a transcript (gathered
        there until the frame it belongs to) and an undecodable frame
        all yield ``None``; the caller just reads on.

        Args:
            timeout: Seconds to wait for a frame (positive).

        Raises:
            TimeoutError: When no frame arrived within *timeout*.
            ConnectionClosed: When the connection closed (any other
                error the reader hit is raised as is).
        """
        try:
            frame = self._frames.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"no frame within {timeout:.1f}s") from None
        if isinstance(frame, BaseException):
            raise frame
        try:
            whole = self._joiner.feed(json.loads(frame))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        return None if whole is None else whole[0]

    def reconnect(
        self,
        window: float,
        seen: _Observed,
        deadline: float | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        """Replace the lost connection and have the daemon replay the run's tab.

        The first drop opens a reconnect window of *window* seconds,
        closed by the ``replayDone`` of the replay asked for below
        (:meth:`replay_done`).  Within it the client connects again at
        once, then after :data:`_RECONNECT_FIRST_BACKOFF_SECONDS`,
        twice that, ... up to :data:`_RECONNECT_MAX_BACKOFF_SECONDS`
        between attempts (each logged at INFO).  An attempt that finds
        no thread to dial, write or read on (the process is out of
        threads) failed like one that finds no daemon.  A connection that
        was established but died before the daemon replayed the run is
        one more failed attempt of the same window: the next one waits
        its turn, so a daemon that accepts and drops at once is not
        hammered, and the window is not restarted.  The new connection
        is sent a ``resumeSession`` for the run's tab and its chat and
        task (see :func:`_resumable`), scoped to this connection and
        tagged with a fresh :attr:`replay_id`: the daemon re-attaches
        the tab to the task if it still runs (a ``status
        running=true``), sends the transcript so far (``task_events``,
        holding a ``result`` published while the client was away) and
        ends with ``replayDone``.  Live events of the tab reach the new
        connection from the moment it is open, so the replay may repeat
        some of them; :meth:`_Observed.absorb` tolerates that.
        :attr:`alive` and :attr:`pending_end` start over.

        The waits between attempts honour the calling tool call's Stop
        (:func:`_wait_interruptible`) and end at *deadline*, the
        caller's own: the pauses and the opening handshake are capped
        by it, and once it has passed no further attempt is made —
        the method returns with no new connection (the dropped one
        stays closed, so nothing is left to read) and :func:`run`'s
        loop acts on its timeout as it would on a live connection: a
        plain ``TimeoutError``, or the ``stop_on_timeout`` stop, which
        :func:`_stop_and_await_confirmation` sends after a reconnect of
        its own (no deadline, the same window; the window is never
        restarted by any of this).  A *cancel* set meanwhile ends the
        attempts the same way: :func:`run`'s loop then sends its stop
        through that reconnect of the stop path instead of waiting out
        a backoff first.

        Args:
            window: Seconds the window opened by the first drop lasts
                (ignored while one is open).
            seen: What the run reported so far (its chat and task ids
                name the tab's task to the daemon); its ``reconnects``
                is incremented on success.
            deadline: :func:`run`'s absolute ``time.monotonic()``
                deadline, or ``None`` for none.
            cancel: :func:`run`'s *cancel* event, or ``None``.

        Raises:
            ConnectionLostError: When no connection was established
                within the window; the task may still be running.
        """
        _close_quietly(self.ws)
        if self._give_up_at is None:
            self._give_up_at = time.monotonic() + window
            self._window = window
            self._backoff = _RECONNECT_FIRST_BACKOFF_SECONDS
            self._attempts = 0
        elif self.replay_id:
            # The window's last attempt established a connection, and
            # it died before the daemon replayed the run (that replay
            # was still due): the next attempt waits its turn.
            self._pause_or_give_up(
                self._give_up_at,
                "the re-established connection dropped before the daemon replayed the run",
                deadline,
                cancel,
            )
        give_up_at = self._give_up_at
        replay_id = uuid.uuid4().hex
        # Before the first stamped event the run has no persisted id:
        # the run token names it then, so the daemon replays THIS run
        # and not the chat's latest row (another task's transcript).
        # ``recovery``: this is a transport recovery, not a user asking
        # for the tab.  The daemon restores this connection's
        # subscription and transcript, but a tab the user closed while
        # the run went on stays closed (audit1101 S4 F2).  The run is
        # named by what it reported itself: a row the tab's live events
        # named since the window's first reconnect can be another run's.
        own = seen if self._own is None else self._own[0]
        resume = {
            "type": "resumeSession",
            "tabId": self._tab_id,
            "chatId": own.chat_id,
            "taskId": own.task_id or own.run_token,
            "scoped": True,
            "recovery": True,
            "replayId": replay_id,
        }
        while True:
            if (deadline is not None and time.monotonic() >= deadline) or (
                cancel is not None and cancel.is_set()
            ):
                # The caller's timeout or cancel wins: no replay is due
                # any more (the connection one was due on is gone).
                self.replay_id = ""
                return
            self._attempts += 1
            logger.info(
                "sorcar daemon connection lost; reconnecting (attempt %d) to resume tab %s",
                self._attempts, self._tab_id,
            )
            remaining = give_up_at - time.monotonic()
            open_timeout = min(10.0, max(remaining, 1.0))
            if deadline is not None:
                open_timeout = min(open_timeout, max(deadline - time.monotonic(), 0.0))
            try:
                self._connect_and_resume(resume, open_timeout)
                break
            except (ConnectionError, RuntimeError) as exc:  # RuntimeError: out of threads
                self._pause_or_give_up(give_up_at, str(exc), deadline, cancel)
        self._joiner = local_endpoint.FrameJoiner()
        self.replay_id = replay_id
        self.alive = False
        self.pending_end = None
        seen.reconnects += 1
        logger.info(
            "reconnected to the sorcar daemon on attempt %d; tab %s resumed (task %s)",
            self._attempts, self._tab_id, seen.task_id or "pending",
        )

    def _connect_and_resume(self, resume: dict[str, Any], open_timeout: float) -> None:
        """Open a new daemon connection, send *resume* on it and make it :attr:`ws`, being read.

        Args:
            resume: The ``resumeSession`` command re-attaching the run's tab.
            open_timeout: Seconds allowed for the connection handshake.

        Raises:
            ConnectionError: When the connection could not be opened, or
                closed before *resume* was written.
            RuntimeError: When the process is out of threads: the dial, the
                write and the reader each need one.

        The connection is closed again whatever ends the send or keeps the
        reader from starting: a closed daemon side (``ConnectionClosed``,
        translated), a write timeout, or the ``KeyboardInterrupt`` a Stop
        injects (re-raised as is).  The inbox is given it, with the queue
        of its frames, as the last step that closing covers: returned to
        :meth:`reconnect` to store, it was nobody's on the way, and a Stop
        raised there left its socket and reader thread alive for good
        (:func:`run` closes :attr:`ws`, the dropped one until then).
        """
        ws = local_endpoint.connect(
            self._endpoint_file, open_timeout=open_timeout, max_size=_MAX_LINE_BYTES, parts=True,
            bundle=True, slices=True,
        )
        try:
            local_endpoint.send(ws, json.dumps(resume))
            frames = _read_frames(ws)
            self.ws, self._frames = ws, frames
        except ConnectionClosed as exc:
            _close_quietly(ws)
            raise ConnectionError(
                f"the sorcar daemon closed the new connection at once: {exc}"
            ) from exc
        except BaseException:
            _close_quietly(ws)
            raise

    def _pause_or_give_up(
        self,
        give_up_at: float,
        why: str,
        deadline: float | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        """Wait the window's current backoff before its next attempt, or give up.

        Args:
            give_up_at: The open window's ``time.monotonic()`` deadline.
            why: What ended the last attempt, for the log and the error.
            deadline: The caller's own deadline (see :meth:`reconnect`),
                which caps the pause; ``None`` for none.
            cancel: The caller's *cancel* event, which ends the pause
                (see :meth:`reconnect`); ``None`` for none.

        Raises:
            ConnectionLostError: When the window is spent.
        """
        remaining = give_up_at - time.monotonic()
        if remaining <= 0:
            raise self._expired(why)
        pause = min(self._backoff, remaining)
        if deadline is not None:
            pause = min(pause, max(deadline - time.monotonic(), 0.0))
        logger.info(
            "reconnect attempt %d failed (%s); next try in %.1fs", self._attempts, why, pause,
        )
        _wait_interruptible(pause, cancel)
        self._backoff = min(self._backoff * 2, _RECONNECT_MAX_BACKOFF_SECONDS)

    def _expired(self, why: str) -> ConnectionLostError:
        """Return the error of a reconnect window spent without the run resumed.

        Args:
            why: What the last attempt of the window ended with.
        """
        return ConnectionLostError(
            "The sorcar daemon connection was lost and the run was not resumed "
            f"within {self._window:g}s ({self._attempts} attempt(s)): {why}"
        )

    def replay_due_within(self) -> float | None:
        """Return the seconds the open window leaves for the due replay (``None``: none is due).

        A reconnect's ``resumeSession`` may go unanswered: the daemon
        accepted the connection but never replays the run (the request
        was lost on the way, or the daemon is wedged).  The window the
        first drop opened bounds that silence too: :func:`run` caps its
        receive timeout with this before every receive, so the wait ends
        at the window's deadline instead of at the next drop.

        Raises:
            ConnectionLostError: When the window is spent and the replay
                has not arrived; the task may still be running.
        """
        if not self.replay_id or self._give_up_at is None:
            return None
        remaining = self._give_up_at - time.monotonic()
        if remaining <= 0:
            raise self._expired("the re-established connection delivered no replay of the run")
        return remaining

    def absorb_replay(
        self, frame: dict[str, Any], seen: _Observed, charged: dict[str, dict[str, Any]],
    ) -> None:
        """Fold the replayed transcript *frame* (a ``task_events`` of the due replay) into *seen*.

        The transcript holds every event so far of one task of the run,
        including those the live stream already delivered: that task's
        sums of *charged* start over so the ``ancestor_charged`` deltas
        of repeated events are subtracted once (see
        :func:`_net_totals`), and the run's other tasks keep theirs.
        The run's result starts over too: the one seen so far is an
        older task's, or this task's again, and must not pass for the
        result of a task whose transcript has none (the daemon lost the
        run in a later ``<task>`` block than the one that returned it).
        Nor does what a block returned that the run is not known to
        have ended with: the daemon marks its frame ``run_continues``
        (it died between two blocks, say, or before it recorded the
        block's end, and that block is the last it has of the run).
        A transcript of another replay (one a user's history click
        broadcast to the tab) is ignored.  The run's own report, kept
        apart from the tab's live events (:meth:`absorb_live`), gets
        the transcript too.

        Args:
            frame: The ``task_events`` frame of the run's tab.
            seen: What the run reported so far; updated in place.
            charged: The :func:`_net_totals` sums of each task (see
                :meth:`_Observed.absorb`); the replayed task's are
                replaced.
        """
        if not self.replay_id or frame.get("replayId") != self.replay_id:
            return
        for kept, sums in (self._keep_own(seen, charged), (seen, charged)):
            kept.result = None
            replayed: dict[str, dict[str, Any]] = {}
            for event in frame.get("events") or []:
                if isinstance(event, dict):
                    kept.absorb(event, replayed)
            if frame.get("run_continues"):
                kept.result = None
            sums.update(replayed)
            # The daemon replays the tasks of the run oldest first, so the
            # last transcript's is the run's task now: also one whose live
            # events came ahead of an older task's transcript.
            task = str(frame.get("task_id") or "")
            if task and task in kept.totals:
                kept.task_id = task

    def _keep_own(
        self, seen: _Observed, charged: dict[str, dict[str, Any]],
    ) -> tuple[_Observed, dict[str, dict[str, Any]]]:
        """Return the run's own report of the due replay, a copy of *seen* and *charged* at first.

        Taken before the first event since the reconnect is folded:
        until then *seen* holds what the run reported itself.
        """
        if self._own is None:
            self._own = copy.deepcopy((seen, charged))
        return self._own

    def absorb_live(
        self, event: dict[str, Any], seen: _Observed, charged: dict[str, dict[str, Any]],
    ) -> None:
        """Fold the live *event* of the run's tab into *seen* (:meth:`_Observed.absorb`).

        While a replay is due the event may be of a run another client
        started in the tab since this one ended, so the run's own
        report is kept apart first (:meth:`replay_done` goes back to it
        when the daemon says the run was over).

        Args:
            event: A display event of the run's tab, off the live stream.
            seen: What the run reported so far; updated in place.
            charged: The :func:`_net_totals` sums of each task (see
                :meth:`_Observed.absorb`); updated in place.
        """
        if self.replay_id:
            self._keep_own(seen, charged)
        seen.absorb(event, charged)

    def restore_own(self, seen: _Observed, charged: dict[str, dict[str, Any]]) -> None:
        """Put the run's own report (:meth:`absorb_live`) back into *seen* and *charged*.

        Called when the daemon found the run over (:meth:`replay_done`)
        and when the wait ends while a replay is due (the window spent,
        a timeout, a stop): the tab's live events since the reconnect
        may be those of a run another client started in the tab, whose
        result, spend and task id must not pass for this run's.  A no-op
        when no live event came while a replay was due.

        Args:
            seen: What the run reported so far; updated in place.
            charged: The :func:`_net_totals` sums of each task (see
                :meth:`_Observed.absorb`); updated in place.
        """
        own, self._own = self._own, None
        if own is not None:
            own[0].reconnects = seen.reconnects
            vars(seen).update(vars(own[0]))
            charged.clear()
            charged.update(own[1])

    def replay_done(
        self,
        seen: _Observed,
        charged: dict[str, dict[str, Any]],
        stopping: bool,
        attached: bool | None,
    ) -> dict[str, Any] | None:
        """End the due replay; return the terminal status :func:`run` must act on, or ``None``.

        Called on the replay's ``replayDone``.  A terminal status held
        back meanwhile (:attr:`pending_end`) is returned now that the
        transcript it refers to has been absorbed.  Without one, a task
        the daemon re-attached as running (:attr:`alive`) goes on, and
        the wait with it (``None``); a task the daemon did not report
        running is over — a sub-agent's replay carries no status at
        all, only its transcript — so a synthetic terminal status is
        returned for it.

        A run the daemon found over (*attached* is ``False``) reported
        all it did in the transcripts replayed: *seen* and *charged*
        go back to the run's own report (:meth:`absorb_live`), and the
        tab's live events since the reconnect count for nothing, a
        status among them included.  They are those of a run another
        client started in the tab meanwhile: its result and spend
        passed for this run's, and its ``running=true`` kept this
        client waiting for its end.

        Args:
            seen: What the run reported so far; updated in place.
            charged: The :func:`_net_totals` sums of each task (see
                :meth:`_Observed.absorb`); updated in place.
            stopping: Whether :func:`run` has sent a stop and awaits its
                confirmation (a confirmed stop needs no result).
            attached: The marker's ``attached``: whether the daemon
                attached the tab to the run, still running (``None``:
                the marker does not say).

        Raises:
            ConnectionLostError: When the task is over but no ``result``
                was seen, live or replayed, and no stop is pending: the
                daemon lost the task (a restart) while the client was
                away, and an empty result would misreport that as the
                task's own failure.
        """
        self.replay_id = ""
        self._give_up_at = None  # the daemon is back: a later drop opens a new window
        ended, self.pending_end = self.pending_end, None
        if attached is False:
            ended, self.alive = None, False
            self.restore_own(seen, charged)
        self._own = None
        if ended is None and self.alive:
            return None
        if seen.result is None and not stopping:
            raise ConnectionLostError(
                "The sorcar daemon connection was lost and, once back, the daemon "
                "reported the task neither running nor finished with a result"
            )
        return ended or {"type": "status", "running": False, "tabId": self._tab_id}


_OUTCOME_SECONDS = 10.0
"""How long :func:`outcome_of` waits for the daemon's whole answer."""


def outcome_of(lost: LostRun, timeout: float = _OUTCOME_SECONDS) -> TaskResult | None:
    """Ask the daemon what the run *lost* names ended with; ``None`` while that is not known.

    One recovery ``resumeSession`` on a connection of its own, read up
    to its ``replayDone`` and closed: the question a reconnect of
    :func:`run` asks (:meth:`_Inbox.reconnect`), decided as
    :meth:`_Inbox.replay_done` decides it.  The run is over when the
    daemon attached the tab to no running task and the run has a
    result, live or in the rows replayed: its totals are then those of
    every row of the run, a block that ran after the wait ended
    included.  A run the daemon still has, one it replays no result
    of (it knows nothing of the run, or died in it), a replay it could
    not read and a daemon that does not answer within *timeout* all
    leave the question open.

    Args:
        lost: The ``lost_run`` of the abort that ended the run's wait.
        timeout: Seconds allowed for the connection and the answer.

    Returns:
        The run's :class:`TaskResult`, or ``None``.
    """
    seen, charged = copy.deepcopy((lost.seen, lost.charged))
    replay_id = uuid.uuid4().hex
    resume = {
        "type": "resumeSession",
        "tabId": lost.tab_id,
        "chatId": seen.chat_id,
        "taskId": seen.task_id or seen.run_token,
        "scoped": True,
        "recovery": True,
        "replayId": replay_id,
    }
    deadline = time.monotonic() + timeout
    ws: ClientConnection | None = None
    try:
        ws = local_endpoint.connect(
            lost.endpoint_file, open_timeout=timeout, max_size=_MAX_LINE_BYTES, parts=True,
            bundle=True, slices=True,
        )
        local_endpoint.send(ws, json.dumps(resume))
        inbox = _Inbox(ws, lost.endpoint_file, lost.tab_id)
        inbox.replay_id = replay_id
        # Checked around every receive: a tab that keeps streaming (a
        # newer run in it) would otherwise hold the answer past *timeout*,
        # and a frame taken after it is no answer within it.
        while (remaining := deadline - time.monotonic()) > 0:
            event = inbox.recv_event(remaining)
            if (
                time.monotonic() >= deadline
                or not isinstance(event, dict)
                or event.get("replayId") != replay_id
            ):
                continue
            if event.get("type") == "task_events":
                inbox.absorb_replay(event, seen, charged)
            elif event.get("type") == "replayDone":
                over = event.get("attached") is False and not event.get("error")
                return seen.task_result() if over and seen.result is not None else None
        logger.info(
            "the sorcar daemon did not say in %gs how run %s ended", timeout, seen.run_token
        )
        return None
    except (ConnectionError, ConnectionClosed, OSError, RuntimeError, TimeoutError) as exc:
        logger.info("the sorcar daemon did not say how run %s ended: %s", seen.run_token, exc)
        return None
    finally:
        if ws is not None:
            _close_quietly(ws)


def _send(ws: ClientConnection, cmd: dict[str, Any]) -> None:
    """Send one command frame, raising ``OSError`` when the connection is gone.

    Args:
        ws: The connected daemon connection.
        cmd: The JSON command to send.

    Raises:
        OSError: When the frame could not be written within
            :func:`local_endpoint.send`'s deadline, the connection is
            gone, or no thread could be started to write it (the
            process is out of threads; the connection is closed then).
    """
    try:
        local_endpoint.send(ws, json.dumps(cmd))
    except (ConnectionClosed, RuntimeError) as exc:  # RuntimeError: out of threads
        raise OSError(str(exc)) from exc


def _send_stop(ws: ClientConnection, tab_id: str, run_token: str) -> None:
    """Send the daemon a run-token-guarded ``stop`` for *tab_id*.

    Shared by :func:`run`'s stop-on-timeout path and the abort-cascade
    in its ``finally`` block: both stops MUST carry the run token (so
    the daemon's ``_signal_stop`` guard rejects the stop when the tab
    was reused by a newer run), and a drifted duplicate would desync
    that guarantee.

    Args:
        ws: The connected daemon connection.
        tab_id: The run's synthetic tab id.
        run_token: The client-minted per-submission run token.

    Raises:
        OSError: When the stop could not be written.
    """
    _send(ws, {"type": "stop", "tabId": tab_id, "taskId": run_token})


def _stop_and_await_confirmation(
    inbox: _Inbox,
    tab_id: str,
    run_token: str,
    what: str,
    reconnect_seconds: float,
    seen: _Observed,
) -> float:
    """Send the stop for a *what* task and return the confirmation deadline.

    Args:
        inbox: The run's daemon connection.
        tab_id: The run's synthetic tab id.
        run_token: The client-minted per-submission run token.
        what: ``"cancelled"`` or ``"timed-out"``, for the error text.
        reconnect_seconds: How long to try reconnecting when the stop
            cannot be written on a broken connection (0: not at all);
            see :func:`run`.
        seen: What the run reported so far (a reconnect resumes its
            task, so one is tried only when :func:`_resumable`).

    Returns:
        The ``time.monotonic()`` deadline by which the daemon's terminal
        status must confirm the stop (:data:`_STOP_CONFIRM_GRACE_SECONDS`).

    Raises:
        ConnectionLostError: When the stop could not even be sent, so
            the task was neither stopped nor confirmed dead — raising a
            plain ``TimeoutError`` would let a caller claim "was
            stopped"; the broken daemon connection is surfaced instead,
            like every other mid-run connection failure.  Before giving
            up, the connection is re-established once
            (:meth:`_Inbox.reconnect`, within *reconnect_seconds*) and
            the stop sent on the new one.
    """
    # Clocked before the send: a slow but
    # successful send must not extend the caller's wait.
    deadline = time.monotonic() + _STOP_CONFIRM_GRACE_SECONDS
    try:
        _send_stop(inbox.ws, tab_id, run_token)
    except OSError as send_exc:
        if not _resumable(seen, reconnect_seconds):
            raise ConnectionLostError(
                "The sorcar daemon connection failed while "
                f"stopping the {what} task: {send_exc}"
            ) from send_exc
        logger.info(
            "the stop of the %s task could not be sent (%s); reconnecting", what, send_exc,
        )
        try:
            inbox.reconnect(reconnect_seconds, seen)
            _send_stop(inbox.ws, tab_id, run_token)
        except OSError as again:  # a reconnect given up is one too (ConnectionLostError)
            raise ConnectionLostError(
                "The sorcar daemon connection failed while "
                f"stopping the {what} task: {again}"
            ) from again
        # The grace starts once the stop is actually on its way.
        deadline = time.monotonic() + _STOP_CONFIRM_GRACE_SECONDS
    return deadline


def _run_ended(aborted: BaseException | None, seen: _Observed) -> bool:
    """Whether :func:`run` exits knowing its task is over on the daemon.

    True once the task's terminal status was accepted (every normal
    return and confirmed stop follows one) and on a refused run
    (nothing ran).  Any other exit (a plain timeout, an unconfirmed
    stop, a lost connection or machine, an abort whose cascaded
    ``stop`` is unconfirmed) may leave the task running, even after
    its ``result``: the daemon broadcasts that before the task thread
    persists and cleans up.

    Args:
        aborted: The exception :func:`run` exits with, or ``None``.
        seen: What the run's event stream reported.
    """
    return seen.ended or isinstance(aborted, RunRefusedError)


def run_command(
    prompt: str,
    *,
    tab_id: str,
    run_token: str,
    work_dir: str = "",
    scope_work_dir: str = "",
    parent_task_id: str = "",
    parent_tab_id: str = "",
    parent_reviewer: bool = False,
    side_channel: bool = False,
    cron_job: bool = False,
    user_initiated: bool = False,
    model: str = "",
    chat_id: str = "",
    system_prompt: str = "",
    sea_path: str = "",
    max_budget: float | None = None,
    model_config: dict[str, Any] | None = None,
    use_web_tools: bool | None = None,
    auto_classify: bool | None = None,
    use_memory: bool | None = None,
    compaction: bool | None = None,
    is_parallel: bool = True,
    add_to_system_prompt: str = "",
    add_to_prompt: str = "",
    tool_profile: str = "",
    docker_image: str = "",
    inherit_tools: bool = False,
    isolated_repos: dict[str, str] | None = None,
    workspace: str = "",
    provenance: dict[str, str] | None = None,
    timeout: float | None = None,
    machine: str = "",
    machine_id: str = "",
    sea_command: str = "",
    attachments: list[dict[str, str]] | None = None,
    budget_cap: float | None = None,
    model_owns_endpoint: bool | None = None,
    no_user: bool = False,
) -> dict[str, Any]:
    """Encode a run's arguments as the ``run`` command :func:`run` sends the daemon.

    One wire field per argument; the setting arguments land in the
    fields :data:`~kiss.agents.sorcar.sea_apply.SETTING_FIELDS`
    names, and *provenance* marks which of them the caller passed
    explicitly.  Pure: :func:`run` sends what this returns.  The
    arguments not listed below are those of :func:`run`.

    Args:
        prompt: The task text.
        tab_id: The tab the run is shown under.
        run_token: The client-minted per-submission run token.
        cron_job: Whether the run is a cron run, settled: :func:`run`
            has read the environment for its ``None``.
        sea_path: The resolved SEA file (``""`` for none).
        timeout: The seconds recorded as the run's ``timeout`` setting
            (``None`` for the daemon default).
        budget_cap: The bound a dispatch puts on the run's budget, the
            caller's unreserved remainder and no more than the job's
            reservation (``agent_dispatch.budget_cap_of``; wire field
            ``budgetCap``, set only when not ``None``); the daemon
            lowers the effective ``maxBudget`` to it after the SEA's
            settings apply.
        model_owns_endpoint: Whether the endpoint *model_config* names
            is *model*'s own (its ``MY_MODELS.json`` entry's) rather
            than the run's, as the caller the configuration is
            inherited from recorded it (wire field
            ``modelOwnsEndpoint``, set only when not ``None``).  The
            daemon takes it for the configuration as sent; without it,
            its own read of the registry answers.
        machine: The registered remote machine the run executes on
            (wire field ``machine``, set only when non-empty).
        machine_id: The key, or the address, of the machine *machine*
            named when the caller read it (wire field ``machineId``,
            set only when non-empty): the daemon refuses the run when
            the name is another machine's by the time it binds the tab.
        sea_command: The registered command whose SEA the executing
            daemon runs as its own copy (wire field ``seaCommand``,
            set only when non-empty).
        attachments: The prompt's files, each ``{"mimeType", "data"}``
            with base64 *data* (wire field ``attachments``, set only
            when non-empty).
        no_user: Whether no signed-in person sent the run: a process of
            a cron command job does (wire field ``noUser``, set only
            when true; see :data:`CRON_JOB_ENV`).

    Returns:
        The command dict.
    """
    settings = {
        "work_dir": work_dir,
        "model": model,
        "chat_id": chat_id,
        "max_budget": max_budget,
        "model_config": model_config,
        "use_web_tools": use_web_tools,
        "auto_classify": auto_classify,
        "use_memory": use_memory,
        "compaction": compaction,
        "tool_profile": tool_profile,
        "docker_image": docker_image,
    }
    cmd: dict[str, Any] = {
        "type": "run",
        "prompt": prompt,
        "tabId": tab_id,
        "taskId": run_token,
        **{SETTING_FIELDS[key]: value for key, value in settings.items()},
        "tabScopeWorkDir": scope_work_dir,
        "parentTaskId": parent_task_id,
        "parentTabId": parent_tab_id,
        "parentReviewer": parent_reviewer,
        "sideChannel": side_channel,
        "cronJob": cron_job,
        "systemPrompt": system_prompt,
        "seaPath": sea_path,
        "isParallel": is_parallel,
        "appendToSystemPrompt": add_to_system_prompt,
        "appendToPrompt": add_to_prompt,
        "inheritTools": inherit_tools,
        "isolatedRepos": dict(isolated_repos or {}),
        "workspace": workspace,
        "provenance": provenance or {},
        "timeout": timeout,
    }
    if machine:
        cmd["machine"] = machine
    if machine_id:
        cmd["machineId"] = machine_id
    if sea_command:
        cmd["seaCommand"] = sea_command
    if attachments:
        cmd["attachments"] = list(attachments)
    if budget_cap is not None:
        cmd["budgetCap"] = budget_cap
    if model_owns_endpoint is not None:
        cmd["modelOwnsEndpoint"] = model_owns_endpoint
    if no_user:
        cmd["noUser"] = True
    if user_initiated:
        cmd["userInitiated"] = True
    return cmd


def new_tab_id() -> str:
    """Return a fresh id for the tab a run is shown under (:func:`run`'s *tab_id*)."""
    return f"api-{uuid.uuid4().hex}"


def run(
    prompt: str,
    *,
    work_dir: str = "",
    scope_work_dir: str = "",
    parent_task_id: str = "",
    parent_tab_id: str = "",
    parent_reviewer: bool = False,
    side_channel: bool = False,
    cron_job: bool | None = None,
    user_initiated: bool = False,
    model: str = "",
    chat_id: str = "",
    system_prompt: str = "",
    sea_path: str = "",
    max_budget: float | None = None,
    model_config: dict[str, Any] | None = None,
    use_web_tools: bool | None = None,
    auto_classify: bool | None = None,
    use_memory: bool | None = None,
    compaction: bool | None = None,
    is_parallel: bool = True,
    add_to_system_prompt: str = "",
    add_to_prompt: str = "",
    tool_profile: str = "",
    docker_image: str = "",
    inherit_tools: bool = False,
    isolated_repos: dict[str, str] | None = None,
    workspace: str = "",
    provenance: dict[str, str] | None = None,
    timeout: float | None = 3600.0,
    stop_on_timeout: bool = False,
    record_timeout: float | None = None,
    endpoint_file: str | Path | None = None,
    cancel: threading.Event | None = None,
    running: threading.Event | None = None,
    machine: str = "",
    machine_id: str = "",
    sea_command: str = "",
    attachments: list[dict[str, str]] | None = None,
    budget_cap: float | None = None,
    model_owns_endpoint: bool | None = None,
    reconnect_seconds: float = 300.0,
    tab_id: str = "",
) -> TaskResult:
    """Run *prompt* as a task on the local Sorcar daemon and block until done.

    Connects to the ``kiss-web`` daemon's local WSS endpoint, sends
    the same ``run`` command a chat page would, streams the task's
    events, and returns once the daemon reports the task finished.

    Args:
        prompt: The task instruction to run.
        work_dir: Working directory for the task; the daemon's current
            default is used when empty.
        scope_work_dir: The CALLING workspace recorded on the task's
            tab in the daemon's shared tab registry (``scopeWorkDir``),
            kept separate from *work_dir* (the channel/cron scratch
            directory a standalone dispatch executes in).
            Informational only: every client shows every registry tab
            whatever folder it runs in.  Empty (the default) records
            nothing.  Irrelevant for a sub-agent run (non-empty
            *parent_task_id*), which gets no registry tab at all.
        parent_task_id: The persisted ``task_history`` row id of the
            CALLING task, when this run is dispatched on behalf of one
            (the ``run_agent`` tool).  Non-empty marks the run as a
            SUB-AGENT of that task, giving its tab the same frontend
            behavior as a ``run_parallel`` sub-task: no top-level tab
            of its own — instead every client viewing the parent gets
            a nested sub-agent tab (via the run's ``new_tab``
            broadcast), the run's history row nests under the parent
            task, and a ``subagentDone`` broadcast stops the tab's
            running indicator when the run ends.  Empty (the default)
            runs as an ordinary top-level task.  It is a
            client/UI-transport parameter with no SEA
            setting: a dispatched script must not be able to re-parent
            itself under an unrelated task.
        parent_tab_id: Frontend tab id of the calling task's tab,
            forwarded on the sub-agent's ``new_tab`` broadcast so the
            chat page knows which tab spawned it (nested placement and
            cascade-close).  Only meaningful with *parent_task_id*;
            empty spawns a parentless sub-agent tab, exactly like a
            headless ``run_parallel`` fan-out.  No SEA setting.
        parent_reviewer: Whether the dispatched run belongs to a
            reviewer's sub-tree — the caller is a reviewer sub-agent,
            or *prompt* itself is a review task (see
            :mod:`kiss.agents.sorcar.fanout_guard`).  Stamped on the
            child's ``_subagent_info`` so it and its helpers keep the
            read-only ``review`` tool profile.  Only meaningful with
            *parent_task_id*; no SEA setting, for the same
            reason as *parent_task_id*.
        side_channel: Whether the run is a side channel of the parent
            — a sub-agent whose result is delivered into the PARENT's
            transcript (the ``/ask`` answer panel), so its own nested
            tab is scaffolding that is closed when the run ends and
            never re-opened by a replay.  Persisted on the child's
            history row; only meaningful with *parent_task_id*; no
            SEA setting.
        user_initiated: True only for a frontend passing through a task
            the user explicitly started, e.g. a prompt typed on a CLI.
            By default a top-level API run is automatic: its history row
            is hidden until the Chats list's Cron chip is turned on,
            even when *cron_job* is false. Does not affect permissions.
        cron_job: Whether the run is a cron run: one the scheduler
            launched (an in-chat job; prompt jobs are recognised by
            their preamble) or one that a cron command job's script
            starts.  ``None`` (default) takes it from the environment:
            true when :data:`CRON_JOB_ENV` is ``1``, which the scheduler
            sets for every command job.  Persisted as the history row's
            ``is_cron`` flag, which the CHATS list hides unless its Cron
            chip is on; no SEA setting.  A cron run is recorded without
            a user, and so is every run sent from inside a command job,
            whatever this argument says (see :data:`CRON_JOB_ENV`).
        model: Model name; the daemon's selected default when empty.
        chat_id: Optional existing chat session id to continue.  Pass
            the ``chat_id`` of a previous :class:`TaskResult` to run
            this task in the same chat — the agent then sees the prior
            tasks and results of that chat as context.  A new chat is
            started when empty.
        system_prompt: Optional custom system prompt for the run.
            When non-empty it is used as the system prompt of the
            agent AND of every sub-agent it spawns (``run_parallel``),
            replacing the default system prompt shipped in
            ``src/kiss/SYSTEM.md``.  The daemon still appends its
            per-run operational instructions (work directory, process
            id, ``$KISS_HOME/AGENTS.md``) so the agent's tool contract
            keeps working.  Empty (default) runs with the default
            system prompt as usual.
        sea_path: Optional path — a string — to a Python
            file defining a Sorcar Extension Agent (SEA) that
            configures this run **on the daemon**.  When non-empty, the
            daemon loads the file's one subclass of
            :class:`kiss.agents.seas.base.base_sea.BaseSea` and applies
            its methods (:mod:`kiss.agents.sorcar.sea_commands`,
            :func:`kiss.agents.sorcar.sea_apply.apply_sea`) on top
            of the values passed to this call: a setting the SEA
            declares replaces the parameter of the same name; one it
            does not declare keeps the value passed here.

            File format — one class deriving from ``BaseSea`` that
            overrides any of its methods (every one has an identity
            default)::

                from kiss.agents.seas.base.base_sea import BaseSea

                class MySea(BaseSea):
                    def description(self) -> str: ...            # /xxx help text
                    def settings(self, settings: dict) -> dict:  # settings | {kind, run() keywords}
                        ...
                    def prompt(self, task: str) -> str: ...      # the task text -> the prompt
                    def system_prompt(self, system_prompt: str) -> str:  # assembled -> the run's
                        ...
                    def tools(self, tools: list) -> list: ...    # toolset -> the run's toolset
                    def llm_call_hook(self, new_messages: list) -> list: ...
                    # the verdicts: ALLOW, refuse(text) (tool hook only), end_run(result)
                    def tool_call_hook(self, name: str, args: dict) -> Verdict: ...
                    def llm_response_hook(self, reply: LLMReply) -> Verdict: ...
                    def register_as_model(self) -> bool: ...     # model-picker entry
                    def on_picked_as_model(self, work_dir: str) -> str: ...

            A SEA extends another by deriving from its class (the
            launcher runs every class of the chain, base first; do not
            call ``super()``).  ``settings`` returns its argument with
            any of the keyword parameters of this function except the
            transport, identity and prompt ones (``prompt`` and
            ``system_prompt`` are the methods above, not settings)
            laid over it: ``work_dir``, ``model``, ``chat_id``,
            ``max_budget`` (finite),
            ``model_config``, ``use_web_tools``, ``auto_classify``,
            ``use_memory``, ``tool_profile``, ``docker_image``; plus
            two dispatcher keys: ``timeout`` (seconds a ``run_agent``
            call waits for this SEA's sub-task) and ``locked`` (keys an
            explicit caller argument may not change).  ``prompt(task)``
            receives the task text and returns the prompt body; every
            ``{task_id}`` of the result is replaced by
            *parent_task_id*.  A ``None`` value, or ``""`` for a
            string key, means "no override".  The base class says what
            the SEA is: ``BaseSea`` changes nothing; ``WorkerSea``
            lays the worker defaults under the explicit keys
            (``auto_classify``, ``use_web_tools``, ``use_memory`` all
            off) and drops the worktree tools; ``ChannelSea``
            (a worker) marks a messaging channel: it defaults
            ``work_dir`` to ``$KISS_HOME/channel_work`` and locks it
            with the worker keys, gives the run the channel preamble
            and a workspace held for the run, makes a ``run_agent``
            sub-task of it inherit nothing from the caller, and lists
            it as a channel.

            ``system_prompt(system_prompt)`` receives the run's
            assembled system prompt (the base prompt plus
            *add_to_system_prompt*) and returns the run's: the same
            text with additions, or a replacement.  ``tools(tools)``
            receives the built-in toolset and returns the run's: a list
            of tool callables (never a file path); with
            ``"tool_profile": "none"`` it starts empty, so what it
            returns and ``finish`` are the run's whole tool set (the
            default ``SYSTEM.md`` prompt, whose workflow rules name
            ``Read``, ``Edit``, ``Bash`` and the browser tools, should
            then usually be replaced by a ``system_prompt`` written for
            the tools the run has).  Each tool's name, docstring
            (Google-style ``Args:`` section) and annotated
            keyword-bindable parameters define the tool schema the
            agent sees, exactly like a native tool.

            The two hook methods are passed to the underlying
            :meth:`kiss.core.kiss_agent.KISSAgent.run` of every
            task-executor sub-session of the task's agent (internal
            helper sessions, e.g. the failed-session trajectory
            summarizer, are not hooked).  Per that method's contract,
            ``llm_call_hook(new_messages)`` is called before every LLM
            call and its return value replaces the new messages about
            to be sent, and ``tool_call_hook(name, args)`` is called
            before every tool call and returns a ``Verdict``: the tool
            executes on ``ALLOW``; on ``refuse(text)`` the model is
            given *text* as the tool's result instead; on
            ``end_run(result)`` the run ends with *result*.
            ``llm_response_hook(reply)`` is called after every model
            reply with its text, tool calls and token usage and returns
            ``ALLOW`` or ``end_run(result)``.  The hooks apply
            to the task's own agent, not to sub-agents it spawns via
            ``run_parallel``.

            A SEA whose ``register_as_model()`` returns ``True`` is
            listed in the model picker under its command name (the
            bundled ``autorouter`` and ``bestrouter``); picking it runs
            every task of the tab through the SEA on the model its
            ``settings()["model"]`` names (else the default model),
            with the protocol its ``system_prompt`` method adds to the
            system prompt.

            Everything the script defines runs **in the daemon
            process**; nothing is serialized by the client.
            ``timeout``, *stop_on_timeout*, *endpoint_file*,
            *scope_work_dir*, *parent_task_id*, and *parent_tab_id*
            have no settings key by design: the first three are
            client-transport parameters — the script only runs on the
            daemon that *endpoint_file* selects, *timeout* bounds this
            client's local wait, and *stop_on_timeout* picks this
            client's timeout behavior — and *scope_work_dir* /
            *parent_task_id* / *parent_tab_id* are the CALLING task's
            identity, which the script must not be able to forge.  The
            *sea_path* itself is resolved against this
            process's working directory and validated eagerly.  A
            broken SEA (deleted before the daemon reads it,
            raising at import time, a non-callable getter, a raising
            ``settings()`` or getter, an unknown settings key or
            kind, or a wrong-typed value) stops the task: the daemon
            fails the run and the returned :class:`TaskResult` carries
            the diagnostic error in its ``text`` with ``success=False``.
        max_budget: Per-task budget override in USD; ``None`` uses the
            daemon's configured default.
        model_config: Per-task model configuration override (custom
            endpoint / headers); ``None`` uses the daemon's configured
            model endpoint.  Must be JSON-serializable.
        use_web_tools: Per-task browser-tool enablement override,
            mapped to the agent's ``web_tools`` toggle
            (:meth:`kiss.agents.sorcar.sorcar_agent.SorcarAgent.run`);
            ``None`` uses the daemon's configured default (the
            settings panel's "Use web tools" checkbox, persisted as
            ``use_web_browser``).
        auto_classify: Per-task override of pre-run task
            classification (``kiss.agents.sorcar.task_classifier``),
            which runs one lightweight model call before the task — a
            typed question to a decisions model when an OpenRouter key
            is configured and the settings panel's "Use Jev"
            checkbox (``classify_with_decisions``) is on, else a
            non-agentic call on the run's own LLM — to pick the system
            prompt (lite vs. full).  ``True`` forces classification on,
            ``False`` skips it — the run then uses the full system
            prompt — and ``None`` (the default) uses the daemon's
            configured default (the settings panel's "Classify tasks
            before running" checkbox, persisted as ``classify_tasks``).
        use_memory: Per-task persistent-memory override
            (``kiss.core.memoryfield``), mapped to the agent's
            ``use_memory`` toggle
            (:meth:`kiss.agents.sorcar.sorcar_agent.SorcarAgent.run`).
            ``True`` gives the run (and its ``run_parallel``
            sub-agents) the ``memory_*`` tools plus the
            ``MEMORY_PROTOCOL`` prompt block, ``False`` withholds
            them, and ``None`` (the default) uses the daemon's
            configured default (the settings panel's "Use persistent
            memory" checkbox, persisted as ``use_memory``, or the
            daemon process's ``KISS_USE_MEMORY`` environment
            variable).  A boolean override never bypasses the memory
            safety gates: a run without the basic toolset (the
            ``none`` tool profile), a Docker run, or a
            caller-supplied ``model_config["system_instruction"]``
            stays memory-free even with ``True``.
        compaction: Per-task context-compaction override, mapped to
            the agent's ``compaction`` option
            (:meth:`kiss.agents.sorcar.sorcar_agent.SorcarAgent.run`).
            ``False`` keeps the run (and the sub-agents that inherit
            it) from replacing old tool outputs in its context with
            stubs; ``True`` or ``None`` (the default) lets it compact
            while the daemon's global Compaction setting (the settings
            panel's "Compaction" checkbox, persisted as ``compaction``)
            is on.
        is_parallel: Whether the agent gets the ``run_parallel`` tool
            (the user's parallel-mode toggle).  Defaults to True.
        add_to_system_prompt: Extra text appended to the run's
            system prompt when the agent is executed — after the
            default ``SYSTEM.md`` prompt (or the *system_prompt*
            replacement) and before the daemon's per-run operational
            instructions.  ``run_parallel`` sub-agents inherit the
            suffix on their own system prompts, like a *system_prompt*
            replacement, so the extra instructions constrain the whole
            task tree.  Empty (default) appends nothing.
        add_to_prompt: Extra text appended to the executed task
            prompt.  A multi-``<task>`` *prompt* runs the agent once
            per subtask, and the text is appended to EACH subtask's
            prompt.  The appended text is part of the prompt the agent
            actually runs with, so it is also what the chat history
            records and what follow-up tasks of the same chat see as
            context.  Empty (default) appends nothing.
        tool_profile: Name of the tool profile the task's built-in
            toolset is cut down to — a key of
            :data:`kiss.agents.sorcar.sorcar_agent.TOOL_PROFILES`
            (the composites ``"full"``, ``"review"``, ``"assistant"``,
            ``"bash"`` or the groups ``"shell"``, ``"edit"``,
            ``"browser"``, ``"memory"``, ``"agents"``, ``"mcp"``,
            ``"apps"``, ``"skills"``, ``"user"``, ``"decide"``,
            ``"control"``), or
            several keys joined with ``+`` for the union of their
            tools (``"shell+edit+memory"``); ``bash`` is the
            single-command runner of the bundled ``/sh`` agent:
            ``Bash`` and ``finish`` only; ``none`` keeps no built-in
            tool at all (``finish`` plus what the SEA's ``tools()``
            returns, the bundled ``/ask`` agent).  Empty
            (the default) keeps the daemon's usual choice (the full
            toolset).
            An unknown name stops the task with a diagnostic error.
        docker_image: Run the task's file and shell tools (``Bash``,
            ``run_commands_parallel``, ``Read``, ``Edit``, ``Write``)
            inside a Docker container instead of on the daemon's host.
            An image name (``"python:3.12"``) starts a fresh container
            that is removed when the task ends; ``container:<name-or-id>``
            attaches to a container the caller already runs and leaves
            it running.  ``run_parallel`` sub-agents share the task's
            container.  ``bash_job`` and persistent memory are
            unavailable in a Docker run.  Empty (default) runs the
            tools on the host.
        isolated_repos: Repository root -> worktree directory of the
            calling agent's git worktrees (its ``isolated_repos()``).
            The task never creates a worktree for one of these
            repositories: it edits the caller's worktree, which the
            caller merges.  Carried on the wire because a caller run
            outside the daemon (the CLI) has no registered state for
            the daemon to read it from.
        inherit_tools: Whether the task also gets the extra tools of
            the task *parent_task_id* names — the tool callables that
            parent's SEA added through ``tools()`` (and those the
            parent inherited itself), resolved on the daemon from the
            running parent (a callable cannot travel the wire).  They
            are added to the task's built-in toolset before the task's
            own SEA's ``tools()`` sees it, skipping names the task
            already has; a SEA on the ``none`` tool profile keeps
            exactly its own set.
            ``run_agent`` sets this for the
            sub-tasks it dispatches in path mode, so a sub-task that
            inherits the caller's system prompt also has the tools
            that prompt refers to.  ``False`` (default) adds nothing;
            ignored without *parent_task_id*.
        workspace: Workspace/account identifier for multi-account
            channels.  A channel SEA's run (``channel: True``) holds
            it (``KISS_CHANNEL_WORKSPACE``) for its whole lifetime, so
            its channel tools load that account's credentials; empty
            means ``"default"``.  Ignored by every other run.
        provenance: Where the command's values come from, ``{setting
            key: "explicit" | "inherited"}`` (see
            :mod:`kiss.agents.sorcar.run_config`): a field the caller
            was given explicitly, or one it filled from the agent
            calling it.  Recorded in the task's ``task_settings`` event
            (``inherited``), so the result's ``ran:`` line and the
            persisted history show which values the sub-task took over.
            ``None`` (default): every value is a persisted setting or
            the daemon's default.
        timeout: Maximum seconds to wait for the task to finish;
            ``None`` waits indefinitely.  With *stop_on_timeout* it is
            also sent to the daemon (wire field ``timeout``), which
            records it in the task's ``task_settings`` event.
        stop_on_timeout: Whether a *timeout* expiry also STOPS the
            task.  ``False`` (the default) keeps the documented
            timeout contract — the caller stops waiting, the task
            keeps running.  With ``True`` the client sends the daemon
            a ``stop`` for the task and keeps reading until the task's
            terminal status confirms it is dead (waiting up to
            :data:`_STOP_CONFIRM_GRACE_SECONDS`; on a wedged daemon
            :class:`StopUnconfirmedTimeoutError` is raised instead,
            the stop then staying best-effort) before raising the
            ``TimeoutError``.
            ``True`` is for callers that must not let the task outlive
            the wait (the ``/ask`` side channel, ``commands.py``).  The
            ``run_agent`` dispatch does not use it: its ``timeout``
            bounds the call only, and its sub-task is stopped through
            *cancel* (an ``agent_job`` kill, or the calling run's end).
            When the task finished ON ITS OWN — a SUCCESSFUL terminal
            ``result`` AND the terminal status raced the stop onto the
            wire — the completed :class:`TaskResult` is returned
            instead of a ``TimeoutError`` that would discard the
            finished work (only natural completions carry ``success:
            true``; every daemon stop/cancel/failure path broadcasts
            ``success: false``).  A successful result WITHOUT the
            terminal status never settles the wait: the daemon's
            persistence / worktree cleanup still run
            after the result is emitted, so only the terminal status
            proves the task is dead, and the grace expiring with just
            the result in hand raises
            :class:`StopUnconfirmedTimeoutError` all the same.
        record_timeout: A bound to send as the wire field ``timeout``
            (recorded in the task's ``task_settings`` and checked
            against a SEA's locked ``timeout``) when this wait itself
            has none: ``run_agent`` waits here without a deadline on a
            job thread and bounds the call by joining that thread, so
            it passes the call's bound through this.  ``None`` sends
            *timeout* when *stop_on_timeout*, else nothing.
        endpoint_file: Daemon endpoint file override; empty or
            ``None`` means :func:`local_endpoint.default_endpoint_path`
            (``$KISS_SORCAR_LOCAL`` or ``$KISS_HOME/sorcar-local.json``).
        cancel: An event the caller may set from another thread to
            stop the task (``agent_job(..., "kill")``): the daemon is
            sent a ``stop`` and the wait continues until the task's
            terminal status confirms it is dead (or the confirmation
            grace expires), then :class:`CancelledError` is raised with
            ``confirmed`` set accordingly.  ``None`` (the default)
            waits for the task or the timeout.
        running: An event set when the task's initial ``status
            running=true`` arrives — the moment its tab exists on every
            client.  Not set by a wait that ends without one: the
            ``run_agent`` job thread sets it after recording the
            dispatch's outcome, so a ``wait="false"`` call woken by it
            either has a tab to report or the finished result.
        machine: The name of a registered remote machine
            (:func:`kiss.agents.sorcar.machines.load_machines`) the
            task executes on: the local daemon forwards the ``run``
            to that machine's daemon and relays its frames back
            (:mod:`kiss.server.remote_tabs`), so this wait is the same.
            *work_dir* and *sea_path* are then paths on that machine
            (*sea_path* is still checked to exist here).  Empty (the
            default) runs the task on the local daemon.
        machine_id: The key, or the address, of the machine the caller
            means by *machine*: the run is refused when the name is
            another machine's by the time the daemon binds the tab.
        sea_command: The name of a registered command: the executing
            daemon runs its own copy of that command's SEA (the wire
            field ``seaCommand``, resolved by the daemon's SEA
            pipeline; an unknown name fails the run).  How a run on a
            *machine* names a SEA that machine has under its own
            paths; it replaces *sea_path*.  Empty (the default) sends
            *sea_path*.
        attachments: Files sent with the prompt (an image or PDF the
            user attached), each ``{"mimeType", "data"}`` with base64
            *data* — the webapp's ``submit`` wire shape.
        budget_cap: The bound a ``run_agent`` dispatch puts on the
            task's budget (:func:`run_command`); ``None`` for none.
        model_owns_endpoint: A ``run_agent`` dispatch's word on whose
            endpoint the *model_config* it inherited names
            (:func:`run_command`); ``None`` for none.
        reconnect_seconds: How long, in seconds, to keep reconnecting
            when the daemon connection closes while the task runs
            (after its ``status running=true``, with no stop pending).
            The client reconnects to the same endpoint with exponential
            backoff (at once, then 1 s, 2 s, 4 s, ... up to 30 s
            between attempts), re-attaches to its tab and has the
            daemon replay the tab's events, so a ``result`` or terminal
            status published while it was away is still delivered and
            the wait goes on as if nothing had happened
            (``TaskResult.reconnects`` counts the reconnects).  Spend is
            not double counted: the replayed transcript restarts the
            totals.  A stop (*stop_on_timeout*, *cancel*) that cannot be
            written on a broken connection is sent after one such
            reconnect too.  The window opens at the first drop and
            closes once the daemon has replayed the run; a connection
            that dies before that is one more attempt within it, and
            one that stays silent spends it too.  A *timeout* that
            expires while the client is still trying ends the wait on
            time, as it would on a live connection (the attempts stop;
            with *stop_on_timeout* the stop is still sent after one
            reconnect, as above).  When the run is not resumed within
            the window (no connection, or no replay on the one
            established), :class:`ConnectionLostError` is raised with
            the spend seen so far.  A run the daemon has not named yet (no
            chat or task id was announced, so there is nothing to
            re-attach to) is not resumed either.  ``0`` keeps the
            pre-reconnect behaviour: the first close raises
            :class:`ConnectionLostError` at once.
        tab_id: The tab the run is shown under, when the caller chose
            it (:func:`new_tab_id`); empty for a fresh one.

    Returns:
        A :class:`TaskResult` with the result text, success flag, cost
        (USD), total tokens, step count, chat id, and task id of the
        task.  ``chat_id`` is the daemon chat session id and
        ``task_id`` the persisted ``task_history`` row id — both
        usable later to look up or resume the run in the daemon's
        history.

    Raises:
        ValueError: When *prompt* is empty or blank, or when
            *sea_path* is neither empty nor the path string
            of an existing Python source, bytecode or extension module (see
            :func:`resolve_sea_path`).
        ConnectionError: When no daemon is reachable at the endpoint
            or the ``run`` cannot be sent: no task was started.
        ConnectionLostError: When the daemon drops the connection
            after the ``run`` was sent and before the task started, or
            while a stop awaits its confirmation, or when a connection
            lost mid-run is not re-established within
            *reconnect_seconds* (or the daemon, once back, reports the
            task neither running nor finished); when the daemon loses
            its connection to the *machine* running the task (a
            terminal status marked ``lost``); or when a stop
            (*stop_on_timeout*, *cancel*) cannot be sent on the broken
            connection even after one reconnect (a plain
            ``TimeoutError`` would falsely imply the task was stopped):
            the task may still be running.  A subclass of
            ``ConnectionError``.
        TimeoutError: When the task does not finish within *timeout*
            seconds (never raised when *timeout* is ``None``).  The
            client then disconnects and the task keeps running —
            unless *stop_on_timeout* is true, in which case the task
            is first stopped and its terminal status awaited (see the
            parameter's documentation).
        StopUnconfirmedTimeoutError: When *stop_on_timeout* is true
            and the stop was sent but the daemon never confirmed the
            task's death within :data:`_STOP_CONFIRM_GRACE_SECONDS` —
            the task may still be running.  A subclass of
            ``TimeoutError``, so a plain ``except TimeoutError`` still
            catches it.
        StoppedOnTimeoutError: When *stop_on_timeout* is true and the
            daemon confirmed the stop; its ``result`` carries the
            stopped task's spend.  A subclass of ``TimeoutError``.
        RunRefusedError: When the daemon refuses the ``run`` (an
            ``error`` event with ``code: "prompt_refused"``, e.g. while
            a self-update is being installed): no task was started, so
            the wait ends at once with the daemon's reason instead of
            lasting the whole *timeout*.

    Every other abort of the wait — most importantly the
    ``KeyboardInterrupt`` injected when the CALLING task is stopped
    while blocked in a ``run_agent`` dispatch — additionally sends the
    daemon a ``stop`` for the dispatched task's tab before
    disconnecting.  Without the cascade, the orphaned sub-task kept
    running invisibly.  A timeout intentionally does NOT stop the task (see above) unless
    *stop_on_timeout* is true: by default the caller chose to stop
    waiting, not to cancel the work.  Such an abort's exception gets a
    ``task_result`` attribute: a :class:`TaskResult` with the spend the
    dispatched task had reported so far, so the caller can still
    charge it.

    Before disconnecting, the client asks the daemon to close the run's
    tab (``closeTab``) once the task is known to be over: its terminal
    status arrived (the run returned or its stop was confirmed; a
    ``result`` alone is no proof) or the run was refused.  A task
    that may still be running keeps its tab on every
    surface until a user closes it.  A sub-agent run's tab is closed on
    every exit: no surface shows it (they show the parent's nested tab).
    """
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    scheduled = os.environ.get(CRON_JOB_ENV) == "1"
    if cron_job is None:
        cron_job = scheduled
    sea_file = resolve_sea_path(sea_path)
    tab_id = tab_id or new_tab_id()
    # Client-minted per-submission run token.  Echoed on the run's
    # ``status`` events, and — critically — sent with the
    # abort-cascade ``stop`` below so the daemon only stops THIS run:
    # a late stop must never kill a newer run that reused the tab.
    run_token = uuid.uuid4().hex
    deadline = None if timeout is None else time.monotonic() + timeout
    inbox: _Inbox | None = None
    ws: ClientConnection | None = None
    aborted: BaseException | None = None
    seen = _Observed(chat_id=chat_id, run_token=run_token)
    charged: dict[str, dict[str, Any]] = {}  # see _Observed.absorb
    endpoint_path = Path(endpoint_file) if endpoint_file else None
    try:
        # Held here too: an abort while the inbox is built still closes it.
        ws = local_endpoint.connect(
            endpoint_path,
            open_timeout=10.0 if timeout is None else min(timeout, 10.0),
            max_size=_MAX_LINE_BYTES,
            parts=True,
            bundle=True,
            slices=True,
            wait=True,  # read once: a file the daemon is replacing is not "no daemon"
        )
        inbox = _Inbox(ws, endpoint_path, tab_id)
        cmd = run_command(
            prompt,
            tab_id=tab_id,
            run_token=run_token,
            work_dir=work_dir,
            scope_work_dir=scope_work_dir,
            parent_task_id=parent_task_id,
            parent_tab_id=parent_tab_id,
            parent_reviewer=parent_reviewer,
            side_channel=side_channel,
            cron_job=cron_job,
            user_initiated=user_initiated,
            model=model,
            chat_id=chat_id,
            system_prompt=system_prompt,
            sea_path=sea_file,
            max_budget=max_budget,
            model_config=model_config,
            use_web_tools=use_web_tools,
            auto_classify=auto_classify,
            use_memory=use_memory,
            compaction=compaction,
            is_parallel=is_parallel,
            add_to_system_prompt=add_to_system_prompt,
            add_to_prompt=add_to_prompt,
            tool_profile=tool_profile,
            docker_image=docker_image,
            inherit_tools=inherit_tools,
            isolated_repos=isolated_repos,
            workspace=workspace,
            provenance=provenance,
            timeout=(timeout if stop_on_timeout else None) if record_timeout is None
            else record_timeout,
            machine=machine,
            machine_id=machine_id,
            sea_command=sea_command,
            attachments=attachments,
            budget_cap=budget_cap,
            model_owns_endpoint=model_owns_endpoint,
            no_user=scheduled,
        )
        try:
            local_endpoint.send(inbox.ws, json.dumps(cmd))
        except ConnectionClosed as exc:
            # A plain ConnectionError: the run was never sent, so no task runs.
            raise ConnectionError(
                _oversize_error_text(exc)
                or "The sorcar daemon closed the connection before the task was sent"
            ) from exc
        started = False
        stopping = False  # stop sent (timeout or cancel); awaiting confirmation
        cancelled = False  # the stop was requested through *cancel*
        timeout_msg = f"Task did not finish within {timeout} seconds"
        # Inside a tool call, or with a *cancel* event to watch (the
        # run_agent job thread), the wait wakes often enough for the
        # call's Stop button or an ``agent_job`` kill to feel immediate.
        wake_seconds = (
            _TOOL_CALL_WAKE_SECONDS
            if tool_interrupt.current_tool_call() is not None or cancel is not None
            else _NO_DEADLINE_WAKE_SECONDS
        )
        while True:
            # The calling task's tool-call panel Stop is honored
            # cooperatively: every wake checks it (raising
            # ToolCallInterrupted, which the finally below turns
            # into a stop of the dispatched task).  A background job's
            # kill is the same abort, requested through *cancel*.
            tool_interrupt.raise_if_interrupted()
            if cancel is not None and cancel.is_set() and not cancelled:
                # Stop the task and keep reading until its terminal
                # status confirms it is dead — the same stop-and-confirm
                # as a stop-on-timeout, decided below in the
                # ``stopping`` branches with ``cancelled`` set.  A stop
                # already pending (a timeout stop the task has not yet
                # confirmed) is not sent again: its confirmation grace
                # stays as it is, so a cancel cannot push the wait past
                # the grace the timeout started.
                cancelled = True
                if not stopping:
                    stopping = True
                    deadline = _stop_and_await_confirmation(
                        inbox, tab_id, run_token, "cancelled", reconnect_seconds, seen,
                    )
                continue
            if deadline is None:
                # No deadline: wake periodically so an injected
                # abort (see _NO_DEADLINE_WAKE_SECONDS) can be
                # delivered; the timeout is retried, not an error.
                wait = wake_seconds
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if stop_on_timeout and not stopping:
                        # Stop the timed-out task, then KEEP READING
                        # (bounded by the confirmation grace) until
                        # its terminal status proves it is dead — the
                        # caller must not resume while the child could
                        # still act (see _STOP_CONFIRM_GRACE_SECONDS).
                        stopping = True
                        deadline = _stop_and_await_confirmation(
                            inbox, tab_id, run_token, "timed-out", reconnect_seconds, seen,
                        )
                        continue
                    if stopping:
                        # The confirmation grace expired without a
                        # terminal status: the stop was sent but never
                        # answered, so the task may still be running —
                        # the caller must not be told it was stopped.
                        # Even a stored SUCCESSFUL result is no proof
                        # the task is dead: the agent emits it BEFORE
                        # the daemon's persistence / worktree cleanup
                        # stages run, and a stop can
                        # still take effect during those stages, so
                        # returning the result here would let the
                        # caller (``run_agent``) release its workspace
                        # reservation while the task is still touching
                        # the workspace.  Only the terminal ``status
                        # running=false`` — broadcast by the outermost
                        # ``finally`` of ``task_runner._run_task`` —
                        # proves the task thread exited (see the
                        # terminal-status branch below, the one place
                        # a stored result may be returned).  Nor is
                        # what the tab showed while a replay is due.
                        inbox.restore_own(seen, charged)
                        if cancelled:
                            raise CancelledError(
                                "the stop was sent but not confirmed",
                                seen.task_result(),
                                confirmed=False,
                            )
                        raise StopUnconfirmedTimeoutError(timeout_msg, seen.task_result())
                    raise TimeoutError(timeout_msg)
                # Capped like the no-deadline wait: an injected abort
                # (the calling task's Stop) cannot land inside ``recv``,
                # and a silent daemon would otherwise hold it back —
                # and the cooperative check above — for the whole
                # *remaining*.
                wait = min(remaining, wake_seconds)
            # A replay a reconnect asked for is due within the reconnect
            # window: checked before every receive (a re-established
            # connection that stays silent must not hold the wait past
            # the window), and the receive wakes at its deadline.
            due = inbox.replay_due_within()
            if due is not None:
                wait = min(wait, due)
            try:
                event = inbox.recv_event(wait)
            except TimeoutError:
                # Pure wake-up (or, with a finite deadline, loop back so
                # the remaining<=0 branch above decides between the
                # stop-on-timeout cascade and raising).
                continue
            except ConnectionClosed as exc:
                if not started or stopping or not _resumable(seen, reconnect_seconds):
                    raise _closed_error(exc, seen.reconnects) from exc
                # The task runs on without its client (the drop is the
                # connection's, not the task's): get back to it and
                # have the daemon replay what was missed, instead of
                # reporting a running task as finished.  A stop
                # awaiting its confirmation is not resumed: the
                # connection failure is surfaced as every other one.
                # The wait's own deadline bounds the attempts: past it,
                # the loop goes on without a connection and the
                # ``remaining <= 0`` branch above decides, as usual.  So
                # does a cancel: the cancel branch above sends the stop
                # through the stop path's own reconnect.
                inbox.reconnect(reconnect_seconds, seen, deadline, cancel)
                continue
            if not isinstance(event, dict):
                continue
            etype = event.get("type")
            if etype == "replayDone":
                if event.get("replayId") != inbox.replay_id:
                    continue
                if event.get("error"):
                    # The daemon could not replay the run (its history
                    # cannot be read, say), which says nothing of the
                    # task.  As good as a connection that died before
                    # its replay: it is dropped, and the receive above
                    # takes it from there.
                    logger.info(
                        "the sorcar daemon could not replay the run (%s)", event["error"],
                    )
                    _close_quietly(inbox.ws)
                    continue
                # The replay a reconnect asked for is complete: act on
                # the terminal status it settled, if any.
                ended = inbox.replay_done(seen, charged, stopping, event.get("attached"))
                if ended is None:
                    continue
                event, etype = ended, "status"
            elif event.get("tabId") != tab_id:
                continue
            if etype == "task_events":
                inbox.absorb_replay(event, seen, charged)
                continue
            if inbox.pending_end is not None:
                # The run ended while its replay is due, and its client
                # returns at the ``replayDone``: what the tab is sent
                # meanwhile is of a run started in it since.
                continue
            if etype == "error" and event.get("code") == "prompt_refused":
                # The daemon's ``_refuse_run``: a ``status running=false``
                # (which the branch below ignores, nothing had started)
                # followed by this frame.  No task exists to wait for.
                raise RunRefusedError(
                    f"the sorcar daemon refused the task: "
                    f"{str(event.get('text') or '').strip() or 'refused'}"
                )
            inbox.absorb_live(event, seen, charged)
            if etype == "status":
                if inbox.replay_id and not event.get("running") and not event.get("lost"):
                    # The replay is still due: the result this status
                    # confirms may be in the transcript to come, so the
                    # decision waits for ``replayDone``.
                    inbox.pending_end = event
                    continue
                if not event.get("running") and event.get("lost"):
                    # The daemon lost its stream to the machine running
                    # the task (``RemoteTabs.dropped``): the task may
                    # still be running there, so this terminal status
                    # is no proof of its end, nor is the
                    # ``prompt_refused`` error that follows a refusal.
                    raise ConnectionLostError(
                        f"lost the connection to machine {event['lost']}"
                    )
                if event.get("running"):
                    started = True
                    inbox.alive = True
                    if running is not None:
                        running.set()
                elif stopping:
                    seen.ended = True
                    if seen.result is not None and seen.result.get("success"):
                        # The task finished ON ITS OWN while the client
                        # was declaring the timeout: its successful
                        # result and terminal status were already on
                        # the wire when the stop was sent (the daemon's
                        # run-token-guarded stop is a no-op for a
                        # finished run).  Every daemon-side stop /
                        # cancel / failure path broadcasts its terminal
                        # ``result`` with ``success: false``
                        # (``task_runner._broadcast_failure_result``),
                        # so a successful result can only be a natural
                        # completion — return it instead of discarding
                        # the completed work behind a ``TimeoutError``
                        # that falsely claims the task "was stopped".
                        return seen.task_result()
                    # The terminal status confirms the
                    # stopped-on-timeout task is dead; the run still
                    # timed out.  ``started`` is deliberately not
                    # required here: a stop can interrupt the task
                    # during its setup, BEFORE the initial
                    # ``running=true`` was ever broadcast, while the
                    # daemon's ``finally`` still broadcasts the
                    # terminal ``running=false`` (see
                    # ``task_runner._run_task``) — that is a confirmed
                    # stop, not an unconfirmed one.  The stopped task's
                    # failure result still reports its spend.
                    if cancelled:
                        raise CancelledError(
                            "the task was stopped by the caller",
                            seen.task_result(),
                            confirmed=True,
                        )
                    raise StoppedOnTimeoutError(timeout_msg, seen.task_result())
                elif started or seen.result is not None:
                    # A result before any ``running=true`` means the
                    # task failed during the daemon's setup (chat /
                    # work-dir resolution, a stop injected before the
                    # initial status): ``_run_task`` broadcasts its
                    # failure ``result`` and then the terminal status
                    # from its ``finally``.  Without ``seen.result``
                    # in this condition that terminal status would be
                    # ignored and the loop would wait out the whole
                    # timeout (forever with ``timeout=None``).
                    seen.ended = True
                    return seen.task_result()
    except BaseException as exc:
        aborted = exc
        if inbox is not None:
            # The run may go on without this wait: what names it later,
            # its own report alone while a replay is still due.
            inbox.restore_own(seen, charged)
            exc.lost_run = LostRun(tab_id, seen, charged, endpoint_path)  # type: ignore[attr-defined]
            if not isinstance(exc, _NO_STOP_CASCADE):
                # The dispatched task is stopped below, but whatever it
                # already spent stays spent: hand the caller the latest
                # totals so it can still charge them (``run_agent`` folds
                # them into the stopped calling task).
                exc.task_result = seen.task_result()  # type: ignore[attr-defined]
        raise
    finally:
        # Nothing to cascade when the connect or the inbox failed: there
        # is no task and no tab on the daemon's side.  The connection is
        # closed whatever ends the sends below (a second Stop too).
        try:
            if inbox is not None:
                ws = inbox.ws  # the one a reconnect left
                if aborted is not None and not isinstance(aborted, _NO_STOP_CASCADE):
                    # The wait was aborted — typically by the KeyboardInterrupt
                    # injected when the CALLING task is stopped while blocked
                    # here.  Cascade the stop to the dispatched task: without
                    # it the orphan keeps running invisibly (the exclusions are
                    # explained at ``_NO_STOP_CASCADE``).  Best-effort, like the
                    # closeTab below.
                    # ``taskId`` carries this run's token so the daemon
                    # rejects the stop if the tab was already reused by a
                    # newer run (see ``_signal_stop``'s run_token guard).
                    try:
                        _send_stop(ws, tab_id, run_token)
                    except OSError:
                        pass
                # The synthetic tab is this client's alone, and a disconnect no
                # longer tears tabs down (tabs are global state shared by every
                # client), so ask the daemon to close it once the run is over.
                # A task that may still be running keeps its tab until a user
                # closes it: closing it would remove a running task's tab from
                # every surface.  A sub-agent dispatch's tab is on no surface
                # (they show the parent's ``__sub_`` tab, which the task's own
                # done signal closes), so its close only lets the daemon
                # dispose of the state when the task ends, and is always sent.
                # Best-effort: the daemon may be gone.  ``taskId`` carries
                # this run's token, as on the stop above: the daemon keeps
                # the tab once a newer run was started in it.
                if parent_task_id or _run_ended(aborted, seen):
                    try:
                        _send(ws, {"type": "closeTab", "tabId": tab_id, "taskId": run_token})
                    except OSError:
                        pass
        finally:
            if ws is not None:
                _close_quietly(ws)
