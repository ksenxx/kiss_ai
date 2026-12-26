# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Hermes-style scheduled automations (cron) with delivery to any channel.

Mirrors the Hermes agent's cron design in the simplest possible form:

- Jobs live in one table, ``cron``, of the history database
  (``$KISS_HOME/history.db``): one row per job, the job record as
  JSON.  A save replaces the rows in one transaction and an ``flock``
  guard (``cron/jobs.lock``) makes concurrent ticks and tool calls
  safe.  The ``cron/jobs.json`` of an earlier release is imported
  once and kept beside its old place as ``jobs.json.imported-<time>``.
- The natural-language part is done by the LLM: the :func:`cron_job`
  tool accepts only four normalized schedule forms (interval, 5-field
  cron expression, one-shot duration, one-shot ISO timestamp) and the
  agent translates phrases like "every weekday at 9am" into them.
- The Sorcar agent does not carry the :func:`cron_job` tool itself:
  this module is an *SEA* (``kiss.server.sorcar.run``'s
  ``sea_path`` contract), and a scheduling request is dispatched to
  it with the ``run_agent`` tool as ``run_agent(task, agent="cron")`` — the
  dispatched session gets the :func:`cron_job` tool from
  :func:`tools` and runs in ``$KISS_HOME/cron/work`` (a ``ChannelSea``
  with the ``work_dir`` of :func:`settings`).
- The kiss-web daemon runs the scheduler automatically in a
  background thread (:func:`start_scheduler_thread`): every ~60
  seconds a tick finds due jobs, reschedules them *before* running
  (so the same occurrence never double-fires), and launches each one
  CONCURRENTLY in its own thread and its own scratch directory
  (``$KISS_HOME/cron/runs/<job_id>-<random>``, removed when the run
  ends; an ``in_chat`` job's chat keeps ``$KISS_HOME/cron/chats/<job_id>``)
  so simultaneous jobs never share a working directory.  The
  scheduler thread does not wait for the jobs: a tick that overlaps
  runs from a previous tick is not skipped — it simply leaves the
  jobs that are still running alone (they stay due and are picked up
  by the first tick after they finish) and starts the rest.  Like
  cron, missed occurrences are not made up: a repeating job found
  more than :data:`MISSED_RUN_GRACE_SECONDS` overdue (the daemon was
  down, the machine asleep) is rescheduled from now without running.
  ``kiss-cron --tick`` and ``kiss-cron --daemon`` remain available
  for running the scheduler outside the daemon; in that mode command
  jobs work standalone while prompt jobs still need a reachable
  kiss-web daemon (they are submitted through its local endpoint).
- A prompt job runs as the bundled SEA
  :mod:`kiss.agents.sorcar.cron_prompt_sea` through the same
  ``run_agent`` tool a chat task uses for any ``.py`` SEA
  (:func:`kiss.agents.sorcar.agent_dispatch.make_run_agent_tool`): the
  job's prompt is the task, and its model and ``work_dir`` are the
  tool's arguments — a job that must work inside a specific project
  names that directory, otherwise the run's scratch directory
  (:func:`_run_prompt_job`).  A job that names no model runs on the
  default model of Settings, every run gets the default budget of
  Settings, and a run has no time limit.  A prompt that is a slash
  command with text (``/recommendations now``) runs that SEA directly
  instead, as the chat does.
- An always-on channel gateway (README §19) is best scheduled as a
  COMMAND job — the channel CLI's poll tick, e.g. ``kiss-telegram
  --channel=-100123 --pairing`` — rather than as a prompt job: a tick
  that finds no messages costs no tokens.  :func:`gateway_command`
  builds that command deterministically from the channel and chat
  names.
- Delivery targets are looked up dynamically: any module named
  ``kiss.agents.third_party_agents.<channel>.<channel>_sea`` with a
  ``_make_backend()`` factory can receive results (``telegram:123``,
  ``slack:eng``, ``ntfy``, ...).  This module works without those
  optional channel modules — an unknown channel just yields a
  delivery-error note.  Every run is also appended to a local log
  under ``$KISS_HOME/cron/output/``.  A ``[SILENT]`` summary (or empty
  command output) suppresses delivery, exactly like Hermes.
- ``command`` jobs (Hermes "no_agent" mode) run a shell command with
  no LLM involved; non-empty stdout is delivered verbatim.

Usage::

    kiss-cron --create "morning brief" --schedule "0 9 * * *" \\
        --prompt "Summarize today's HN front page" --deliver telegram:123
    kiss-web   # the daemon ticks the scheduler automatically
"""

import argparse
import asyncio
import contextlib
import functools
import importlib
import io
import json
import logging
import math
import os
import re
import selectors
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from importlib.metadata import entry_points
from pathlib import Path
from typing import IO, Any

import yaml

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.history_columns import CRON_TASK_MARKER, has_table
from kiss.agents.sorcar.sea_files import installed_sea
from kiss.agents.sorcar.useful_tools import _popen_kwargs, _with_env
from kiss.core import guest, singularity, user_context
from kiss.core.config import kiss_home, machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.locked import locked_call
from kiss.core.processes import (
    SIGKILL,
    child_environ,
    exited_unreaped,
    kill_env_marked,
    kill_process_group,
    pid_handed_on,
    start_process_group,
)
from kiss.core.tool_interrupt import call_without_injection, inject_async_exception
from kiss.core.utils import (
    atomic_write_text,
    read_bytes_waiting_for_writer,
    replace_waiting_for_readers,
)

logger = logging.getLogger(__name__)

COMMAND_TIMEOUT_SECONDS = 600.0
"""Seconds a command job may run unless it names its own ``timeout``; a prompt job has no limit."""

type _RunKey = str | tuple[str, str]
"""What a run is registered under (:func:`_run_key`): the job's id, a guest's with the address."""

_running_lock = threading.RLock()
_running: dict[_RunKey, threading.Thread] = {}
"""Job id -> thread of every job run in progress in this process.

Ticks register the thread they launch, ``run_now`` the calling thread.
Process-local: a tick treats a job whose thread is still alive as not
due and ``run_now`` refuses it, so a run that outlasts the job's
interval is never overlapped in the same process.  Another process
(``kiss-cron --tick`` beside the daemon's scheduler) cannot see these
threads: it finds the run by the job's run lock instead, which every
run holds from its launch until its outcome is recorded
(:func:`_job_run_lock`).
"""

_daemon_endpoint_file: str | None = None
"""Endpoint file of the kiss-web daemon hosting this process's scheduler.

Set by :func:`start_scheduler_thread` so prompt jobs — scheduled ticks
and ``cron_job("run_now", ...)`` tool calls executed inside the daemon
alike — are submitted back to the same daemon even when it publishes a
non-default endpoint file.  Read by
:func:`kiss.agents.sorcar.agent_dispatch._daemon_endpoint_file`, which
imports the CANONICAL ``kiss.agents.sorcar.cron_agent`` module: a
dispatched cron session gets its ``cron_job`` tool from a fresh
synthetic copy of this module whose own global is never set, and its
``run_now`` still has to find the recorded endpoint.  Cleared by
:func:`stop_scheduler_thread` when that daemon shuts down, so a later
daemon in the same process (an in-process restart, a test) is not sent
to the dead one's endpoint.
"""
# Covers the largest gap between leap days: eight years, across a century
# year that is none (2096 to 2104).
CRON_SCAN_DAYS = 8 * 366 + 1
DEFAULT_TICK_INTERVAL_SECONDS = 60.0
MISSED_RUN_GRACE_SECONDS = 10 * 60.0
"""How late a repeating job may still run; a later occurrence is missed.

Like cron, the scheduler never catches up on occurrences that passed
while no scheduler was running (the kiss-web daemon was stopped,
restarted by an install, or the machine was asleep): a tick that finds
a repeating job overdue by more than this many seconds reschedules it
from now without running it, so a daemon coming back after a day never
fires every daily job at once.  The window is wide enough for a daemon
restart and for a job that overlapped its own next occurrence by a few
minutes.  One-shot jobs are exempt: they fire once, late, rather than
never.
"""
MAX_STORED_SUMMARY_CHARS = 4000

_UNIT_SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_DURATION_RE = re.compile(r"^(\d+)\s*(s|m|h|d)$")
_INTERVAL_RE = re.compile(r"^every\s+(\d+)\s*(s|m|h|d)$")

_CRON_BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))


def format_schedule_time(timestamp: float) -> str:
    """Return *timestamp* (epoch seconds) as schedule time, e.g. ``2026-09-27 05:00:00 PDT``.

    Schedule time is the local time of the machine running the
    scheduler: cron expressions and ISO timestamps without an offset are
    evaluated in it (:func:`compute_next_run`), and job listings and run
    logs show their times in it.

    Args:
        timestamp: The time in epoch seconds.

    Returns:
        The local date and time with the zone abbreviation.
    """
    return datetime.fromtimestamp(timestamp).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _cron_dir() -> Path:
    """Return the cron state directory (``$KISS_HOME/cron``; a guest's is in the guest's store)."""
    return kiss_home() / "cron"


@singularity.takes_over("multiuser.user_cron")
def _guest_jobs(strict: bool) -> list[dict[str, Any]] | None:
    """Return the stored jobs of the guest this code runs for; ``None`` for the owner.

    A machine of one user has no guest, and its jobs are the table's.
    Where a machine serves several users, each guest has a schedule of
    their own, which the private package keeps in that guest's store.

    Args:
        strict: As for :func:`load_jobs`.
    """
    return None


@singularity.takes_over("multiuser.user_cron")
def _save_guest_jobs(jobs: list[dict[str, Any]]) -> bool:
    """Store *jobs* as the schedule of the guest this code runs for; ``False`` for the owner.

    Args:
        jobs: As for :func:`save_jobs`.
    """
    return False


@singularity.takes_over("multiuser.user_cron")
def _guest_refusal(job: dict[str, Any], others: int = 0) -> str:
    """Return why the guest this code runs for may not have *job* scheduled; ``""`` for the owner.

    Args:
        job: The job as it would be stored and enabled.
        others: How many jobs the store holds besides it.
    """
    return ""


@singularity.takes_over("multiuser.user_cron")
def _guest_run(job: dict[str, Any], run_dir: Path) -> tuple[str, str | None] | None:
    """Run the prompt job *job* of the guest this code runs for; ``None`` for the owner.

    The owner's run is :func:`_run_prompt_job`'s to send.  A guest's is
    sent as that guest, so that the daemon runs it as it runs what the
    guest types.

    Args:
        job: The job dict.
        run_dir: The task's working directory (see :func:`_job_work_dir`).

    Returns:
        ``(status, summary)`` as :func:`_run_prompt_job`.

    Raises:
        UnresolvedRunError: As :func:`_run_prompt_job`.
    """
    return None


@singularity.takes_over("multiuser.user_cron")
def _guest_hold(run: threading.Thread | None = None) -> contextlib.AbstractContextManager[object]:
    """Return the block that keeps open the store of the guest this code runs for.

    A guest's store is sealed once nobody holds it, and a folder made
    in its place meanwhile would be taken for the store.  So it is held
    wherever the job store is worked on (:func:`_jobs_lock`), by the
    thread that works on it, and a run holds it from its launch until
    it is over (:func:`_launch`): that hold is the run's, whichever
    thread gives it back.  The owner has no store to hold.

    Args:
        run: The run thread the hold is for; ``None`` for a hold of the
            calling thread's own.
    """
    return contextlib.nullcontext()


@singularity.takes_over("multiuser.user_cron")
def _tick_guests(stop: threading.Event) -> None:
    """Start the due jobs of the guests of this machine: their part of a scheduler pass.

    Called by :func:`run_scheduler` after the owner's :func:`tick`, and
    never waits for a run.  A machine of one user has no guest: there
    is nothing to start.

    Args:
        stop: The stop event of the scheduler, as for :func:`tick`.
    """


def _run_key(job_id: str) -> _RunKey:
    """Return the key a run of the job *job_id* has in :data:`_running`.

    The job's id, which is unique in one store.  A guest has a store of
    their own, so a guest's run is keyed by the guest's address and the
    id: it is no run of the owner's job, or of another guest's, that
    happens to have the same id.
    """
    ctx = user_context.current()
    return job_id if ctx is None else (ctx.user, job_id)


def _legacy_jobs_path(home: Path | None = None) -> Path:
    """Return the JSON file in which releases before the ``cron`` table kept the jobs.

    Args:
        home: The KISS home the file belongs to; this home when ``None``.
    """
    return (machine_home() if home is None else home) / "cron" / "jobs.json"


def _output_dir() -> Path:
    """Return the directory holding per-job local output logs."""
    return _cron_dir() / "output"


def _runs_dir() -> Path:
    """Return the parent of the per-run scratch directories.

    Every job run gets its own fresh subdirectory here (created by
    :func:`_execute_job`, removed when the run ends, or once the task
    it was kept for ends: :func:`_live_claims`) so concurrent jobs never
    share a working directory.
    """
    return _cron_dir() / "runs"


def _locks_dir() -> Path:
    """Return the directory holding the per-job run locks (:func:`_job_run_lock`).

    One empty file per job that has run, kept like the job's output
    log: a lock file is never unlinked (a later take would lock another
    inode than the run in flight holds).
    """
    return _cron_dir() / "locks"


_SILENCE_TOKENS = frozenset({"[SILENT]", "NO_REPLY"})


def _is_silent(summary: str) -> bool:
    """Return whether *summary* is a Hermes-style silence token.

    A summary that is exactly ``[SILENT]`` or ``NO_REPLY`` (optionally
    wrapped in HTML tags by the daemon's HTML conversion) suppresses
    delivery.

    Args:
        summary: The job's deliverable summary text.

    Returns:
        ``True`` when delivery should be suppressed.
    """
    # ``[^<>]`` (not ``[^>]``) keeps this linear: a summary with many
    # ``<`` and no ``>`` otherwise rescans to the end from each ``<``.
    return re.sub(r"<[^<>]+>", "", summary).strip() in _SILENCE_TOKENS


@contextlib.contextmanager
def _jobs_lock(blocking: bool, timeout: float | None = None) -> Iterator[bool]:
    """Hold the inter-process lock of the job store for the block.

    The same lock serializes the scheduler's tick (non-blocking: an
    overlapping tick skips) and the tool's read-modify-write
    (blocking: the tool waits for a running tick to finish), so a job
    edit can never be overwritten by a stale in-memory save.  The lock
    is :func:`kiss.core.file_lock.exclusive_file_lock`, which owns
    the cross-platform (fcntl/msvcrt/no-op) mechanics, on
    ``cron/jobs.lock``.  The jobs are rows of the history database, but
    its write lock cannot stand in for this one: it is every writer's
    of the database, so a tick could not tell a tick that is selecting
    from a task that is saving an event.

    Every change of the store is made under this lock, so the job file
    an earlier release left is imported as soon as it is held
    (:func:`_import_legacy_jobs`): no change is made ahead of the import.
    A guest's lock is a file of the guest's store, which is held open
    meanwhile (:func:`_guest_hold`): nothing is written where a sealed
    store belongs.

    Args:
        blocking: Whether to wait for the lock (tool path) or give up
            immediately when it is held (tick path).
        timeout: With *blocking*, the most seconds to wait (``None``:
            no limit), for a caller that holds others up meanwhile.

    Yields:
        ``True`` while the lock is held, or ``False`` when *blocking*
        is ``False`` and another process holds it.

    Raises:
        OSError: A guest's store cannot be opened.
        TimeoutError: The lock is still held after *timeout* seconds.
    """
    with (
        _guest_hold(),
        exclusive_file_lock(
            _cron_dir() / "jobs.lock", blocking=blocking, timeout=timeout,
        ) as held,
    ):
        if held and not guest.active():  # the job file is the owner's, as the table is
            _import_legacy_jobs()
        yield held


def _job_run_lock(job_id: str) -> Any:
    """Return a context manager taking the lock a run of *job_id* holds while it lasts.

    The lock is how a scheduler in another process over the same store
    (``kiss-cron --tick`` beside the daemon's) knows the job is running.
    Every run takes it at its launch and keeps it until its outcome is
    recorded (:func:`_launch`, ``cron_job("run_now")``).  It is the
    open lock file's: it ends with the run, or with the process running
    it however that dies, and with nothing else.  A record on the stored
    job could be aged by a step of the clock, removed by another run's
    outcome, or kept alive by a stranger with the dead runner's pid.
    Every take is made under the store lock, so a probe never collides
    with a launch.

    Args:
        job_id: The job's id.

    Returns:
        A context manager yielding ``True`` while the lock is held, or
        ``False`` (holding nothing) when a run of the job has it.
    """
    return exclusive_file_lock(_locks_dir() / f"{job_id}.lock", blocking=False)


_SELECT_JOBS = "SELECT job FROM cron ORDER BY rowid"


def _jobs_of(entries: list[Any]) -> list[dict[str, Any]]:
    """Return the entries of a stored job list that are jobs: objects with an ``id``."""
    return [job for job in entries if isinstance(job, dict) and job.get("id")]


def _tell_apart(jobs: list[dict[str, Any]]) -> None:
    """Give every job of *jobs*, the jobs of a whole store, an id of its own, in place.

    Every step that names a job (its run lock, a run's outcome, pause,
    remove) takes an id for one job.  A later job under an id already
    listed (a job file edited by hand) is therefore listed as
    ``<id>-2``, ``<id>-3``, …, whichever no job of the store has: the
    same id on every read of the store, and the one the first save
    stores it under.  Until that save it is stored under the id it was
    filed with, and by that id the import counts the jobs the table has
    (:func:`_unimported`): told apart within the job file alone, the
    file's second job under an id took a name a job of the table may
    have, and counted as imported.  (A file of such jobs put back by
    hand after that save adds them again: the table then has one row
    under the file's id.)
    """
    taken = {job["id"] for job in jobs if isinstance(job["id"], str)}
    listed: set[str] = set()
    for job in jobs:
        job_id = job["id"]
        if not isinstance(job_id, str):
            continue  # no id a step can name: the tick disables the job
        if job_id in listed:
            number = 2
            while f"{job_id}-{number}" in taken:
                number += 1
            job_id = job["id"] = f"{job_id}-{number}"
            taken.add(job_id)
        listed.add(job_id)


def _new_job_id(jobs: list[dict[str, Any]]) -> str:
    """Return an id for a new job that no job of *jobs* has (the caller holds the store lock)."""
    taken = {str(job["id"]) for job in jobs}
    while (job_id := uuid.uuid4().hex[:8]) in taken:
        pass
    return job_id


def _legacy_jobs(path: Path) -> list[dict[str, Any]] | None:
    """Return the jobs in the job file an earlier release left at *path*.

    Args:
        path: The file (:func:`_legacy_jobs_path`).

    Returns:
        The entries of the file that are jobs (:func:`_jobs_of`), or
        ``None`` when there is no such file.

    Raises:
        OSError: The file is there but cannot be read.
        ValueError: The file is not a JSON list.
    """
    try:
        data = json.loads(read_bytes_waiting_for_writer(path).decode("utf-8"))
    except FileNotFoundError:
        return None
    except ValueError:
        data = None
    if not isinstance(data, list):
        raise ValueError(
            f"{path}, the job file an earlier release left, is not a JSON list"
            " (repair it or move it away)"
        )
    return _jobs_of(data)


def _table_jobs(home: Path | None) -> list[dict[str, Any]]:
    """Return the jobs in the ``cron`` table of a home's history database, in list order.

    Args:
        home: ``None`` for this home, read through the process's own
            connection.  Another home's database
            (:func:`adopt_previous_home_jobs`) is read through a
            read-only connection of its own; one that is not there, or
            is from before the table, holds no jobs.

    Raises:
        sqlite3.Error: The database cannot be read.
        ValueError: A row does not hold JSON.
    """
    if home is None:
        db = persistence._get_db()
        with persistence._rw_lock.read_lock():
            rows = db.execute(_SELECT_JOBS).fetchall()
    else:
        database = home / "history.db"
        if not database.is_file():
            return []
        uri = f"{database.absolute().as_uri()}?mode=ro"
        timeout = persistence._BUSY_TIMEOUT_MS / 1000
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as db:
            rows = db.execute(_SELECT_JOBS).fetchall() if has_table(db, "cron") else []
    return _jobs_of([json.loads(row[0]) for row in rows])


def _id_key(job: dict[str, Any]) -> str:
    """Return the id of *job* as the JSON it is stored as: ``7`` is not the id ``"7"``."""
    return json.dumps(job["id"], sort_keys=True)


def _unimported(
    legacy: list[dict[str, Any]], stored: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return the jobs of a job file an earlier release left that the ``cron`` table lacks.

    A row of the table stands for the file's first job of its id that
    no other row stands for.  So the jobs of an import that committed
    and then could not move the file are counted once, the table's
    record of a job wins over the file's, and a second job under one
    id (a hand edit) that the table has no row for is not lost.  An id
    is compared as it is stored in the job (:func:`_id_key`): the
    malformed job ``7`` of the table, a number, does not stand for the
    file's job ``"7"``, which the table's index column cannot tell from
    it.

    Args:
        legacy: The file's jobs, in file order.
        stored: The table's jobs.

    Returns:
        The jobs of *legacy* to append to the table's, in file order.
    """
    rows = Counter(_id_key(job) for job in stored)
    lacking = []
    for job in legacy:
        key = _id_key(job)
        if rows[key]:
            rows[key] -= 1
        else:
            lacking.append(job)
    return lacking


def _import_legacy_jobs() -> None:
    """Move the jobs of the job file an earlier release left into the ``cron`` table.

    The caller holds the store lock.  The file's jobs that the table
    lacks (:func:`_unimported`) are appended to it in one transaction,
    and only once it has committed is the file moved aside, to
    ``jobs.json.imported-<UTC time>`` beside it: kept, and never read
    again.  So the import happens once however many processes start
    together, and a crash between the two steps costs nothing: the next
    call finds the jobs in the table and only moves the file.  A file
    that cannot be read or is not a JSON list is left exactly as it is,
    with none of it imported: :func:`load_jobs` reports the store as
    damaged until the user repairs the file or moves it away.  So is
    the file beside a table with a row that is no JSON, which nothing
    of the file can be counted against.

    Raises:
        sqlite3.Error: The jobs could not be written to the table (the
            file stays for the next call).
        OSError: The file could not be moved aside once imported; the
            next call tries again.
    """
    path = _legacy_jobs_path()
    try:
        jobs = _legacy_jobs(path)
    except (OSError, ValueError):
        return
    if jobs is None:
        return
    db = persistence._get_db()
    # Jobs carry prompts and commands: the database is made private
    # before it holds them, as the file was (mode 0600).
    persistence._make_db_private()
    with persistence._rw_lock.write_lock(), persistence._immediate_txn(db):
        try:
            stored = _jobs_of([json.loads(row[0]) for row in db.execute(_SELECT_JOBS).fetchall()])
        except ValueError:
            return  # a damaged table, which load_jobs reports: the file stays
        db.executemany(
            "INSERT INTO cron (id, job) VALUES (?, ?)",
            [(str(job["id"]), json.dumps(job)) for job in _unimported(jobs, stored)],
        )
    kept = path.with_name(f"{path.name}.imported-{datetime.now(UTC):%Y%m%dT%H%M%S.%fZ}")
    replace_waiting_for_readers(path, kept)
    logger.info(
        "kiss-cron: imported the %d job(s) of %s into history.db; the file is kept as %s",
        len(jobs), path, kept,
    )


def load_jobs(strict: bool = False, home: Path | None = None) -> list[dict[str, Any]]:
    """Load all cron jobs from the ``cron`` table of the history database.

    The jobs of a job file an earlier release left that is not imported
    yet (:func:`_import_legacy_jobs`: a reader ahead of the first change
    of the store, or another home's store) follow the table's, so no
    reader misses them.  A file that is there but cannot be read makes
    the store damaged as a whole, as it did when the file was the store.

    A gateway command job stored with a channel delivery target (by a
    version without :func:`_gateway_delivery`) is returned with
    ``deliver`` ``none``, so listing, duplicate detection and delivery
    all see the normalised job; the next save persists it.

    Args:
        strict: Raise instead of returning ``[]`` for a damaged store.
            Every read-modify-write caller passes it: saving what a
            damaged store reads as would replace the user's schedules
            with the one job being saved.
        home: The KISS home whose store is read; this home's when
            ``None``.  :func:`adopt_previous_home_jobs` reads another
            home's store with it.

    Returns:
        The list of job dicts in store order; an empty list when the
        store holds no job, or (``strict`` off) is damaged.

    Raises:
        ValueError: ``strict`` and the database or the job file of an
            earlier release cannot be read, or that file is not a JSON
            list (the message says which).
    """
    guests = _guest_jobs(strict)  # a guest's jobs are in no home's table
    if guests is not None:
        return guests
    path = _legacy_jobs_path(home)
    try:
        # The file before the table: an import commits its rows before it
        # moves the file away, so a reader in between finds every job in
        # one of the two.
        legacy = _legacy_jobs(path)
        jobs = _table_jobs(home)
        if legacy is not None and not path.exists():
            # Imported since it was read: the table is the whole store now,
            # and a job of the file may have been removed from it already.
            legacy = None
            jobs = _table_jobs(home)
    except (OSError, sqlite3.Error, ValueError) as exc:
        if strict:
            raise ValueError(f"the cron job store cannot be read: {exc}") from exc
        return []
    # What the import would append.
    jobs += _unimported(legacy or [], jobs)
    _tell_apart(jobs)
    for job in jobs:
        job["deliver"] = _gateway_delivery(
            str(job.get("command", "")), str(job.get("deliver", "local"))
        )
    return jobs


def save_jobs(jobs: list[dict[str, Any]]) -> None:
    """Replace the jobs in the ``cron`` table with *jobs*, in one transaction.

    Readers see the table as it was or as it is now, never in between,
    and its rows keep the order of the list.

    Every change of a store in use is made under the store lock
    (:func:`_jobs_lock`), which imports the job file of an earlier
    release first.  Called outside it, this replaces the table only: a
    job file not imported yet keeps its jobs.

    Args:
        jobs: The complete list of job dicts to store.

    Raises:
        sqlite3.Error: The jobs could not be written; the table is as
            it was.
    """
    if _save_guest_jobs(jobs):
        return
    rows = [(str(job["id"]), json.dumps(job)) for job in jobs]
    db = persistence._get_db()
    # Jobs carry prompts and commands: private on every save, as the
    # job file of earlier releases was (mode 0600).
    persistence._make_db_private()
    with persistence._rw_lock.write_lock(), persistence._immediate_txn(db):
        db.execute("DELETE FROM cron")
        db.executemany("INSERT INTO cron (id, job) VALUES (?, ?)", rows)


def _parse_cron_field(field: str, low: int, high: int) -> set[int] | None:
    """Parse one cron field into the set of matching integer values.

    Supports ``*``, ``*/step``, ``a``, ``a-b``, ``a-b/step``, and
    comma-separated lists of those.

    Args:
        field: The raw field text (e.g. ``"*/15"`` or ``"1,3-5"``).
        low: Smallest legal value for this field.
        high: Largest legal value for this field.

    Returns:
        The set of matching values, or ``None`` when the field is
        invalid.
    """
    values: set[int] = set()
    for item in field.split(","):
        item = item.strip()
        step = 1
        if "/" in item:
            item, _, step_text = item.partition("/")
            if not step_text.isdecimal() or int(step_text) < 1:
                return None
            step = int(step_text)
        if item == "*":
            start, end = low, high
        elif "-" in item:
            a, _, b = item.partition("-")
            if not (a.isdecimal() and b.isdecimal()):
                return None
            start, end = int(a), int(b)
        elif item.isdecimal():
            start = end = int(item)
        else:
            return None
        if start < low or end > high or start > end:
            return None
        values.update(range(start, end + 1, step))
    return values or None


def _parse_cron_expr(expr: str) -> tuple[list[set[int]], bool, bool] | None:
    """Parse a 5-field cron expression into per-field value sets.

    Args:
        expr: A standard 5-field cron expression
            (minute hour day-of-month month day-of-week).

    Returns:
        ``(fields, dom_star, dow_star)`` where *fields* is a list of
        five value sets and the flags record whether day-of-month /
        day-of-week were written as ``*`` (Vixie cron applies its
        either-matches rule based on the literal ``*``, not on the
        covered range).  ``None`` when *expr* is not a valid 5-field
        cron expression.  Day-of-week ``7`` is folded into ``0``
        (both mean Sunday).
    """
    parts = expr.split()
    if len(parts) != 5:
        return None
    fields: list[set[int]] = []
    for part, (low, high) in zip(parts, _CRON_BOUNDS, strict=True):
        values = _parse_cron_field(part, low, high)
        if values is None:
            return None
        fields.append(values)
    if 7 in fields[4]:
        fields[4].discard(7)
        fields[4].add(0)
    return fields, parts[2].startswith("*"), parts[4].startswith("*")


def _cron_date_matches(
    fields: list[set[int]], dom_star: bool, dow_star: bool, dt: datetime
) -> bool:
    """Return whether *dt*'s date matches the cron date fields.

    Uses the standard Vixie cron rule: when both day-of-month and
    day-of-week are restricted (neither written as ``*``), the date
    matches if EITHER matches; otherwise both must match.

    Args:
        fields: Fields from :func:`_parse_cron_expr`.
        dom_star: Whether the day-of-month field was written as ``*``.
        dow_star: Whether the day-of-week field was written as ``*``.
        dt: The local datetime whose date to test.

    Returns:
        ``True`` when the month and day rules all match.
    """
    _, _, dom, month, dow = fields
    if dt.month not in month:
        return False
    dom_ok = dt.day in dom
    dow_ok = (dt.isoweekday() % 7) in dow  # cron: 0 = Sunday
    if not dom_star and not dow_star:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


def is_one_shot(schedule: str) -> bool:
    """Return whether *schedule* fires once (duration or ISO timestamp).

    Args:
        schedule: A normalized schedule string.

    Returns:
        ``True`` for one-shot durations (``"30m"``) and ISO timestamps;
        ``False`` for intervals (``"every 30m"``) and cron expressions.
    """
    text = schedule.strip().lower()
    return not _INTERVAL_RE.match(text) and _parse_cron_expr(schedule.strip()) is None


def compute_next_run(schedule: str, now: float) -> float | None:
    """Compute the next run time (epoch seconds) for a schedule.

    Supported forms:

    - Interval: ``"every 30m"``, ``"every 2h"`` (units ``s m h d``).
    - Cron: standard 5-field expression, e.g. ``"0 9 * * 1-5"``,
      evaluated in the local time of this machine.
    - One-shot duration: ``"30m"``, ``"1d"`` (relative to *now*).
    - One-shot ISO 8601 timestamp: ``"2026-01-15T14:00:00"`` (local
      time unless an offset is given).

    Args:
        schedule: The schedule string.
        now: Current time in epoch seconds.

    Returns:
        The next run time in epoch seconds, or ``None`` when a
        one-shot timestamp is already in the past or no cron match
        exists within the ~8-year scan horizon (which covers the
        largest gap between leap days).

    Raises:
        ValueError: When *schedule* matches none of the supported forms
            (an interval or duration whose count no float holds included).

    Note:
        Cron times use local wall-clock time: around a DST transition a run
        can shift by up to an hour.  Of a job's times in the hour that
        spring-forward skips, the first fires an hour late and the later
        ones are skipped that day; the repeated fall-back hour fires once.
    """
    text = schedule.strip()
    unsupported = (
        f"Unsupported schedule {schedule!r}: use 'every N<s|m|h|d>', a "
        "5-field cron expression, a one-shot duration like '30m', or an "
        "ISO timestamp like '2026-01-15T14:00'"
    )
    m = _INTERVAL_RE.match(text.lower()) or _DURATION_RE.match(text.lower())
    if m:
        try:
            due = now + int(m.group(1)) * _UNIT_SECONDS[m.group(2)]
        except OverflowError:  # a count no float holds
            raise ValueError(unsupported) from None
        if math.isinf(due):  # a count a float holds, whose seconds none does
            raise ValueError(unsupported)
        return due
    parsed = _parse_cron_expr(text)
    if parsed is not None:
        fields, dom_star, dow_star = parsed
        minute_set, hour_set = fields[0], fields[1]
        # A datetime without a time zone is local time, DST rules included.
        dt = datetime.fromtimestamp(now).replace(second=0, microsecond=0)
        dt += timedelta(minutes=1)
        for _ in range(CRON_SCAN_DAYS):
            if _cron_date_matches(fields, dom_star, dow_star, dt):
                day = dt.date()
                while dt.date() == day:
                    # Wall-clock arithmetic drops the fall-back fold, so a
                    # minute of the repeated hour can map to the past.
                    if dt.minute in minute_set and dt.hour in hour_set and dt.timestamp() > now:
                        return dt.timestamp()
                    dt += timedelta(minutes=1)
            else:
                dt = datetime(dt.year, dt.month, dt.day) + timedelta(days=1)
        return None
    try:
        ts = datetime.fromisoformat(text).timestamp()
    except (ValueError, OverflowError, OSError):  # no timestamp, or one no local time holds
        raise ValueError(unsupported) from None
    return ts if ts > now else None


def _deliver_to_channel(channel: str, chat: str, text: str) -> str:
    """Send *text* to one channel agent's backend.

    Imports ``kiss.agents.third_party_agents.<channel>.<channel>_sea``, builds
    its backend with the module's ``_make_backend()`` factory (which
    loads the credentials persisted under ``$KISS_HOME``), and calls
    ``send_message``.

    Args:
        channel: Channel agent short name (e.g. ``"telegram"``,
            ``"slack"``, ``"ntfy"``).
        chat: Chat/channel identifier on that platform; may be empty
            for single-destination channels.
        text: The message text to send.

    Returns:
        A human-readable delivery note (``"sent to ..."`` or an error).
    """
    target = f"{channel}:{chat}" if chat else channel
    try:
        module = importlib.import_module(
            f"kiss.agents.third_party_agents.{channel}.{channel}_sea"
        )
    except ImportError:
        return f"error: unknown channel {channel!r}"
    factory = getattr(module, "_make_backend", None)
    if not callable(factory):
        return f"error: channel {channel!r} does not support delivery"
    backend: Any = None
    try:
        backend = factory()
        # A backend whose connect() also starts receiving (LINE's webhook
        # listener) has a way to get ready for sending alone.
        connect = getattr(backend, "_prepare_delivery", None) or getattr(backend, "connect", None)
        if callable(connect) and connect() is False:
            return f"error: {target}: backend connect failed"
        channel_id = backend.find_channel(chat) or chat
        backend.send_message(channel_id, text)
    except SystemExit:
        return f"error: {target}: channel not authenticated"
    except Exception as e:
        logger.error("Cron delivery to %s failed: %s", target, e, exc_info=True)
        return f"error: {target}: {e}"
    finally:
        if backend is not None:
            with contextlib.suppress(Exception):
                backend.disconnect()
    return f"sent to {target}"


def _deliver(job: dict[str, Any], text: str) -> list[str]:
    """Deliver a job result to all of the job's targets.

    The result is always appended to the job's local log
    (``$KISS_HOME/cron/output/<job_id>.md``); ``local`` and ``none``
    targets add nothing further, and every other target is a
    ``<channel>[:<chat>]`` handled by :func:`_deliver_to_channel`.

    Args:
        job: The job dict (uses ``id``, ``name``, and ``deliver``).
        text: The result text to deliver.

    Returns:
        One note per non-local target describing success or failure.
    """
    _output_dir().mkdir(parents=True, exist_ok=True)
    log_path = _output_dir() / f"{job['id']}.md"
    stamp = format_schedule_time(time.time())
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(f"## {stamp} — {job.get('name', '')}\n\n{text}\n\n")
    notes: list[str] = []
    for target in str(job.get("deliver", "local")).split(","):
        target = target.strip()
        # A guest's job has the log alone: a channel is sent to by the daemon itself.
        if not target or target in ("local", "none") or guest.active():
            continue
        channel, _, chat = target.partition(":")
        notes.append(_deliver_to_channel(channel.strip(), chat.strip(), text))
    return notes


def _same_failure(job: dict[str, Any], text: str | None) -> bool:
    """Return whether *text* repeats the job's previous failed result (same first line).

    The first lines are compared as far as the store keeps a result
    (:data:`MAX_STORED_SUMMARY_CHARS`).  A previous failure a target did
    not get (its delivery note is an error) is no repeat: the user has
    not read it, so it is delivered again.
    """
    if job.get("last_status") in (None, "ok", "silent") or not text:
        return False
    if any(str(note).startswith("error") for note in job.get("last_delivery") or []):
        return False
    previous = str(job.get("last_summary") or "")
    return _first_line(previous) == _first_line(text[:MAX_STORED_SUMMARY_CHARS]) != ""


def _first_line(text: str) -> str:
    """Return the first non-blank line of *text*, stripped."""
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


# Words of a prompt that name a Google connector, with the SEA
# (``kiss.agents.third_party_agents.<sea>.<sea>_sea``) whose
# ``connection_status()`` is checked before the run, and its label.
# Each must start a word of the prompt ("orgcalc" names no calendar).
CONNECTOR_WORDS: dict[str, tuple[str, str]] = {
    "gmail": ("gmail", "Gmail"),
    "google calendar": ("gcal", "Google Calendar"),
    "gcal": ("gcal", "Google Calendar"),
    "google docs": ("gdocs", "Google Docs"),
    "gdocs": ("gdocs", "Google Docs"),
    "google drive": ("gdrive", "Google Drive"),
    "gdrive": ("gdrive", "Google Drive"),
    "google sheets": ("gsheets", "Google Sheets"),
    "gsheets": ("gsheets", "Google Sheets"),
    "google chat": ("googlechat", "Google Chat"),
    "googlechat": ("googlechat", "Google Chat"),
}

#: ``connection_status()`` values that let a run proceed: a live
#: account, or a status the SEA could not determine (Google unreachable).
CONNECTOR_OK_STATUSES = ("ACTIVE", "UNKNOWN")

#: A prompt that (re)connects a connector is the fix, not a victim, of a
#: dead connection: it is not held back by the pre-flight until its own
#: run has failed on that connector (:func:`connector_problem`).  Each word
#: must start a word of the prompt ("blog in" is not "log in").
CONNECTOR_AUTH_WORDS = re.compile(r"\b(?:(?:re-?)?authenticate|re-?connect|log ?in|sign in)")


def _names_connector(text: str, sea: str) -> bool:
    """Return whether *text* names the connector of *sea* by one of its :data:`CONNECTOR_WORDS`.

    The words are its label and its command, and its service id is one
    of them once an underscore separates words like a space, as in the
    error of a signed-out Google tool ("google_drive is not connected;
    call authenticate_google_drive() first").  Each must start a word
    of *text*, as in a prompt ("DebugMail" names no Gmail).
    """
    lowered = text.lower().replace("_", " ")
    return any(
        word_sea == sea and re.search(rf"\b{re.escape(word)}", lowered)
        for word, (word_sea, _) in CONNECTOR_WORDS.items()
    )


def connector_problem(prompt: str, in_chat: bool = False, failure: str = "") -> str | None:
    """Return the fixed message to deliver when a connector the prompt names is not connected.

    Checked before a prompt job is dispatched, so a run never spends
    its steps discovering an expired Gmail connection: one live status
    call per named connector, through the ``connection_status()`` of
    its SEA module (resolved by name like the channel modules, since
    the sorcar layer does not import third-party code).  A status the
    SEA could not determine (``UNKNOWN``) lets the run proceed, and so
    do an ``in_chat`` job (a person is there to finish an OAuth flow)
    and a prompt that asks to authenticate or reconnect a connector,
    until the job's own run has failed with a text that names that
    connector (*failure*): nobody was there to finish the sign-in, or
    the prompt only mentions it ("if Gmail is not authenticated, stop
    instead of trying to authenticate" started an agent every hour for
    weeks in the 2026-12-19 audit).

    Args:
        prompt: The job's prompt text.
        in_chat: Whether the job runs as a message in a new chat.
        failure: The text the job's previous run failed with (``""``
            when it did not fail).

    Returns:
        ``None`` when every named connector is active (or none is
        named), else the message — the same text on every repeat, so
        it is delivered once (see :func:`_execute_job`).
    """
    lowered = prompt.lower()
    if in_chat:
        return None
    reconnects = CONNECTOR_AUTH_WORDS.search(lowered) is not None
    seen: set[str] = set()
    for word, (sea, label) in CONNECTOR_WORDS.items():
        if sea in seen or not re.search(rf"\b{re.escape(word)}", lowered):
            continue
        seen.add(sea)
        if reconnects and not _names_connector(failure, sea):
            continue
        module = importlib.import_module(f"kiss.agents.third_party_agents.{sea}.{sea}_sea")
        status = module.connection_status()
        if status in CONNECTOR_OK_STATUSES:
            continue
        state = "not connected" if not status else f"in state {status}"
        return (
            f"{label} is {state}: this scheduled job cannot run until it is reconnected. "
            f"Open the Connectors panel (or /{sea} authenticate) to reconnect; the job tries "
            "again at each scheduled time and reports this once."
        )
    return None


RUN_CONTEXT_HEADING = "# Run context"
PREVIOUS_TAIL_CHARS = 1_500
RUN_CONTEXT_END = "itself: do not write a log."
"""How :func:`run_context` ends.  The block quotes the previous run's result,
which is text a model wrote: code that reads options from a task text reads
them after the last occurrence of this sentence."""


def run_context(job: dict[str, Any], now: float | None = None) -> str:
    """Return the context block a prompt job's run gets ahead of its prompt.

    The current time (local schedule zone and UTC), the schedule, the
    start of the window this run covers — the watermark ``covered_until``:
    the last *successful* run (silent, or its result delivered to every
    target), or the job's creation while none has succeeded, since a
    failed attempt or an undelivered result covers nothing and the
    window must keep growing until one does; a job stored before the watermark
    existed gets one schedule interval back — the previous attempt and
    the tail of its result, so the run neither spends a turn on
    ``date`` nor reads its own log to find where the last run stopped.
    The runner appends the final summary to the job's log itself, which
    the block says.

    Args:
        job: The job dict (``schedule``, ``covered_until``,
            ``created_at``, ``previous_run_at``, ``last_run_at``,
            ``next_run_at``, ``last_status``, ``last_summary``, ``id``).
        now: The current time (epoch seconds; defaults to the clock).
    """
    now = time.time() if now is None else now
    utc = datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [RUN_CONTEXT_HEADING, f"- Now: {format_schedule_time(now)} ({utc})"]
    schedule = str(job.get("schedule") or "")
    if schedule:
        lines.append(f"- Schedule: {schedule}")
    covered = job.get("covered_until")
    if covered:
        why = (
            "the job was created; no run has succeeded yet"
            if covered == job.get("created_at")
            else "the last successful run"
        )
        lines.append(
            f"- Window start: {format_schedule_time(float(covered))} "
            f"({why}; cover everything since)"
        )
    else:
        started, upcoming = job.get("last_run_at"), job.get("next_run_at")
        interval = float(upcoming) - float(started) if started and upcoming else 0.0
        since = (
            f"{format_schedule_time(now - interval)} (one schedule interval back)"
            if interval > 0
            else "not set (no successful run yet; use your judgement)"
        )
        lines.append(f"- Window start: {since}")
    previous = job.get("previous_run_at")
    if previous:
        state = job.get("last_status") or "unknown"
        lines.append(f"- Previous attempt: {format_schedule_time(float(previous))} ({state})")
    else:
        lines.append("- Previous attempt: none (first run)")
    summary = str(job.get("last_summary") or "").strip()
    if summary:
        tail = summary[-PREVIOUS_TAIL_CHARS:]
        lines.append(
            f"- Previous result ({job.get('last_status') or 'unknown'}, tail):\n" + tail
        )
    lines.append(
        f"- The runner appends your final summary to {_output_dir()}/{job.get('id', '')}.md "
        + RUN_CONTEXT_END
    )
    return "\n".join(lines)


UNATTENDED_MARKER = "Nobody can answer questions; never ask the user anything."
"""Sentence shared by both unattended preambles."""

PROMPT_PREAMBLE = (
    # The first sentence is CRON_TASK_MARKER: the history migration
    # (history_columns.backfill_is_cron) recognises a prompt job's row by
    # it, so reword the rest of the preamble freely but keep that one.
    CRON_TASK_MARKER + " " + UNATTENDED_MARKER + " Your "
    "final summary is delivered verbatim to the job's delivery targets; "
    "reply with exactly [SILENT] if there is nothing worth reporting — "
    "never a bare acknowledgement such as 'OK' or 'tick-OK' — and never "
    "post a heartbeat or status message to a messaging channel "
    "yourself.\n\n"
)
"""Hermes-style preamble prepended to every prompt job's prompt."""

UNATTENDED_CHILD_PREAMBLE = (
    "You are a sub-task of an unattended scheduled automation (cron job). "
    + UNATTENDED_MARKER
    + " Never wait for user approval: when an action is blocked, report "
    "the blocker in your final summary and finish."
)
"""Paragraph added to every sub-task (``run_agent`` / ``run_parallel``)
spawned from an unattended run, so the child inherits the no-questions rule
instead of blocking on ``ask_user_question`` until its timeout.  Appended
through ``append_to_prompt`` (:func:`unattended_child_suffix`), which the
daemon adds after an agent script's ``prompt()`` override has replaced
the prompt body."""

CHAT_TASK_HEADING = "# Task"
"""Heading ``ChatSorcarAgent.build_chat_prompt`` puts in front of the current
task, after the chat history (``# Task`` / ``# Task (work on it now)``)."""


def _current_task_text(agent: Any) -> str:
    """Return the text of the task *agent* is working on now.

    ``task_description`` on a
    :class:`~kiss.agents.sorcar.relentless_agent.RelentlessAgent` (its
    ``prompt_template`` is the per-session template), ``prompt_template``
    on a plain :class:`~kiss.core.kiss_agent.KISSAgent`.  A chat agent's
    text starts with earlier tasks and results; only the part after the
    last :data:`CHAT_TASK_HEADING` is the current task, so an old result
    that quotes a preamble cannot mark a later task as unattended.
    """
    task = getattr(agent, "task_description", "") or getattr(agent, "prompt_template", "")
    return str(task or "").rsplit(CHAT_TASK_HEADING, 1)[-1].strip()


def is_unattended(agent: Any) -> bool:
    """True when *agent* runs an unattended (cron) task or a sub-task of one.

    The daemon's verdict, stamped on the agent at launch
    (``is_unattended``, decided by ``task_runner`` with
    :func:`is_unattended_text` on the task text as SUBMITTED, before a
    SEA's ``prompt()`` may have replaced it, as ``/recommendations``
    does).  An agent the daemon did not launch (a library run) carries
    no stamp: its current task text must then start with
    :data:`PROMPT_PREAMBLE` (a cron prompt job) or end with
    :data:`UNATTENDED_CHILD_PREAMBLE` (a sub-task); a prompt that merely
    quotes the sentence elsewhere is not unattended.

    Args:
        agent: A running agent (see :func:`_current_task_text`), or None.
    """
    stamped = getattr(agent, "is_unattended", None)
    if stamped is not None:
        return bool(stamped)
    return is_unattended_text(_current_task_text(agent))


def is_unattended_text(text: str) -> bool:
    """True when *text* is the task of a cron prompt job or of its sub-task.

    Args:
        text: A task text as the daemon receives it (the appended
            per-run suffix included; white space after it is ignored,
            as :func:`unattended_child_suffix` ignores it).
    """
    return text.startswith(PROMPT_PREAMBLE.strip()) or text.rstrip().endswith(
        UNATTENDED_CHILD_PREAMBLE
    )


def is_cron_run(agent: Any) -> bool:
    """True when *agent* is a cron-launched task or a descendant of one.

    The daemon stamps ``is_cron_job`` on the agent at launch
    (``task_runner``: the ``cronJob`` wire flag of an in-chat job or of
    a task a command job's script starts, or an unattended task text);
    ``dispatch_command`` passes the flag on to every sub-task so the
    whole run is hidden or shown together by the CHATS list's Cron chip.

    Args:
        agent: A running agent, or None.
    """
    return bool(getattr(agent, "is_cron_job", False))


def unattended_child_suffix(append_to_prompt: str) -> str:
    """Return *append_to_prompt* ending with :data:`UNATTENDED_CHILD_PREAMBLE` (once).

    Args:
        append_to_prompt: The sub-task caller's prompt suffix (may be empty).
    """
    if append_to_prompt.rstrip().endswith(UNATTENDED_CHILD_PREAMBLE):
        return append_to_prompt
    return append_to_prompt + "\n\n" + UNATTENDED_CHILD_PREAMBLE


PROMPT_SEA_PATH = installed_sea(Path(__file__).with_name("cron_prompt_sea.py"))
"""The SEA every prompt job runs as (:mod:`kiss.agents.sorcar.cron_prompt_sea`), by the file
it is installed as: the source, or its bytecode where the installation has no source."""


def _job_work_dir(job: dict[str, Any], scratch_dir: Path) -> Path:
    """Return the directory a run of *job* works in.

    Args:
        job: The job dict (uses the optional ``work_dir`` field and
            ``in_chat``).
        scratch_dir: The run's private scratch directory.

    Returns:
        The job's ``work_dir`` when set; otherwise, for an ``in_chat``
        job, its own ``$KISS_HOME/cron/chats/<job_id>`` (created when
        absent): the chat the user continues in after the run (see
        :func:`_run_in_chat_job`) keeps its work directory, which
        *scratch_dir* — removed when the run ends — could not be.  Any
        other job runs in *scratch_dir*.  A guest's job runs where a
        guest may work (:mod:`kiss.core.guest`): in its ``work_dir`` if
        that is such a folder, else in the work folder of the guest's
        home.
    """
    if job.get("work_dir") or guest.active():
        return Path(guest.work_dir(str(job.get("work_dir") or "")))
    if not job.get("in_chat"):
        return scratch_dir
    chat_dir = _cron_dir() / "chats" / str(job["id"])
    chat_dir.mkdir(parents=True, exist_ok=True)
    return chat_dir


def _run_outcome(summary: str, success: bool) -> tuple[str, str | None]:
    """Turn a run's summary into the ``(status, summary)`` a prompt job reports.

    Args:
        summary: The run's summary text
            (:func:`~kiss.agents.sorcar.agent_dispatch.result_summary`;
            may be empty).
        success: Whether the run succeeded.

    Returns:
        ``("silent", None)`` for a successful run with an empty or
        ``[SILENT]`` summary, ``("ok", summary)`` for any other success,
        ``("error", summary)`` for a failed run (``"Task failed"`` when
        its summary is empty or silent: a failure covers no window,
        however quiet it is).
    """
    silent = not summary or _is_silent(summary)
    if success:
        return ("silent", None) if silent else ("ok", summary)
    return "error", ("Task failed" if silent else summary)


def _command_timeout(job: dict[str, Any]) -> float:
    """Return the seconds a run of the command job *job* may take.

    Args:
        job: The job dict (uses the optional ``timeout`` field; ``0`` or
            missing means :data:`COMMAND_TIMEOUT_SECONDS`).

    Raises:
        ValueError: The stored ``timeout`` is one no create accepts
            (:func:`_parse_timeout`): it would bound nothing.
    """
    return _parse_timeout(str(job.get("timeout") or "")) or COMMAND_TIMEOUT_SECONDS


class UnresolvedRunError(TimeoutError):
    """A prompt job's run ended while its daemon task may still be running.

    Raised by :func:`_run_prompt_job` for an interrupted run whose stop
    the daemon never confirmed or a daemon connection lost while the
    task ran; the message is the complete error to record.

    Attributes:
        task_id: The daemon's ``task_history`` row id of the task, which
            claims the job until the row is finished (see
            :func:`_claimed_task_id`); ``""`` when the run ended before
            the daemon named one, so nothing is known to be running.
    """

    def __init__(self, message: str, task_id: str = "") -> None:
        super().__init__(message)
        self.task_id = task_id


def _run_in_chat_job(
    job: dict[str, Any], prompt: str, run_dir: Path, **run_options: Any,
) -> tuple[str, str | None]:
    """Run an ``in_chat`` prompt job as a message typed in a new chat.

    The prompt goes to the daemon verbatim (no unattended preamble, no
    SEA pinned: a ``/command text`` is dispatched by the daemon exactly
    as when typed).  The run's own registry tab (every top-level
    :func:`kiss.agents.sorcar.daemon_client.run` creates one, which the
    ``tabs_state`` broadcast opens on every surface) is the new chat:
    it shows the run and the user answers in it.  The job's
    ``model_name`` (empty: the default model of Settings) and *run_dir*
    are the run's; its budget is the default of Settings and it runs
    until it ends.

    Args:
        job: The job dict (uses ``model_name``).
        prompt: The job's prompt.
        run_dir: The task's working directory (see :func:`_job_work_dir`).
        run_options: Further arguments of
            :func:`kiss.agents.sorcar.daemon_client.run`; none for the
            owner's job.  A guest's run names the tab that makes it the
            guest's (:func:`_guest_run`).

    Returns:
        ``(status, summary)`` as :func:`_run_prompt_job`; the run's
        summary stays in the chat and is also logged to the job's
        output file by the caller.  The task the daemon ran is noted
        on *job* as ``last_task_id``, as :func:`_run_prompt_job` does.

    Raises:
        UnresolvedRunError: When the run was interrupted and the daemon
            never confirmed the stop, or lost its connection (see
            :func:`_run_prompt_job`).
    """
    from kiss.agents.sorcar import daemon_client

    # The CANONICAL module's recorded endpoint, as a prompt job's: this
    # module's own global is never set in the synthetic copy a
    # dispatched cron session's ``run_now`` runs (see
    # :data:`_daemon_endpoint_file`).
    from kiss.agents.sorcar.agent_dispatch import _daemon_endpoint_file as daemon_endpoint_file
    from kiss.agents.sorcar.agent_dispatch import result_summary

    try:
        result = daemon_client.run(
            prompt,
            work_dir=str(run_dir),
            model=str(job.get("model_name") or ""),
            timeout=None,
            endpoint_file=daemon_endpoint_file(),
            # The prompt runs verbatim (no preamble), so the row is
            # marked as a cron run explicitly.
            cron_job=True,
            **run_options,
        )
    except daemon_client.ConnectionLostError as exc:
        # The task may still be running in the chat's directory: the
        # TimeoutError _execute_job records for a prompt job's lost
        # connection, so the user is told rather than shown a plain error.
        lost = getattr(exc, "task_result", None)
        raise UnresolvedRunError(
            f"in-chat job lost its connection to the daemon, so the task MAY STILL BE "
            f"RUNNING (and spending) in {run_dir}: {exc}",
            "" if lost is None else lost.task_id,
        ) from exc
    except (OSError, ValueError) as exc:
        return "error", f"Error: {exc}"
    except BaseException as exc:
        # The wait was interrupted (a Stop, Ctrl-C under the CLI) after
        # the run went out: ``run`` sent the task a stop and left without
        # its confirmation.  One that names no run passes through.
        interrupted = getattr(exc, "task_result", None)
        if interrupted is None:
            raise
        raise UnresolvedRunError(
            "in-chat job was interrupted; the stop was not confirmed, so the task MAY "
            "STILL BE RUNNING (and spending) on the daemon",
            interrupted.task_id,
        ) from exc
    job["last_task_id"] = result.task_id
    return _run_outcome(result_summary(result), result.success)


def _run_prompt_job(
    job: dict[str, Any], scratch_dir: Path, run_dir: Path,
) -> tuple[str, str | None]:
    """Run an LLM cron job in a fresh daemon session.

    Launches :data:`PROMPT_SEA_PATH` as a ``run_agent`` job
    (:func:`kiss.agents.sorcar.agent_dispatch.plan_run_agent`, driven
    here rather than through the tool's text, so that the task id the
    daemon named stays readable when the run ends with an error)
    exactly as a chat task launches any SEA: the task text is
    the Hermes-style preamble followed by the job's prompt, and the
    job's ``model`` travels as the tool's argument: the model the user
    named for the job, or ``""`` for the default model of Settings.  No
    budget travels, so the run gets the default budget of Settings;
    *run_dir* travels as the
    ``work_dir`` option only when the job names one — *scratch_dir* is
    already the tool's default, and an explicit value would clash with
    a SEA that locks its work directory (a channel's ``/slack …``).  A
    prompt that is a slash command with text
    (``/recommendations now``, see
    :func:`kiss.agents.sorcar.sea_commands.slash_command_task`) runs
    that SEA instead, on the preamble plus the trailing text.
    Mirrors Hermes: every run gets a brand-new session (no history),
    with a preamble marking the run as unattended; a ``[SILENT]`` (or
    empty) summary suppresses delivery.  The run has no time limit: it
    is waited for until it ends or the wait is interrupted.

    The run has no parent task (the tool is built without a parent
    agent), so the daemon treats it as a top-level task: no reviewer
    sub-tree marking, no shared budget.

    Args:
        job: The job dict (uses ``id``, ``name``, ``prompt``,
            ``model_name``).
        scratch_dir: The run's private scratch directory (created by
            :func:`_execute_job`), where the SEA lives.
        run_dir: The task's working directory: the job's ``work_dir``
            (a prompt that must run inside a specific project) or
            *scratch_dir*; see :func:`_job_work_dir`.

    Returns:
        ``(status, summary)`` where status is ``"ok"``, ``"error"`` or
        ``"silent"`` (summary ``None`` — nothing to deliver).  Failures
        to reach the daemon and SEA errors come back as ``"error"`` with
        the ``run_agent`` error text.  The ``task_history`` row id of
        the task the daemon ran is noted on *job* as ``last_task_id``
        (the Schedule panel's link to the run's chat,
        :func:`kiss.server.sidebar_panels.cron_jobs_report`); a run
        that ended before the daemon named a task notes none.

    Raises:
        UnresolvedRunError: When the task may still be running: the run
            was interrupted and the daemon never confirmed the stop, or
            the connection to the daemon failed while the task ran.  The
            caller must keep *scratch_dir*; the message is the complete
            error to record and the error names the task when the
            daemon did.
    """
    # Lazy import: agent_dispatch imports this module lazily as well
    # (``_daemon_endpoint_file``), and importing it at module load would
    # pull the whole dispatch layer into ``kiss-cron --list``.
    from kiss.agents.sorcar.agent_dispatch import (
        forget_agent_job,
        join_agent_job,
        kill_agent_job,
        launch_agent_job,
        may_still_run,
        new_agent_job,
        plan_run_agent,
    )
    from kiss.agents.sorcar.sea_commands import slash_command_task
    from kiss.agents.sorcar.sea_settings import script_name

    # First of all: nothing below sends a run as anybody but the owner.
    guests = _guest_run(job, run_dir)
    if guests is not None:
        return guests
    prompt = str(job.get("prompt", ""))
    if job.get("in_chat"):
        return _run_in_chat_job(job, prompt, run_dir)
    # A prompt that is a slash command (``/recommendations now``) runs
    # that SEA directly, as the chat does, with the preamble on its
    # text; any other prompt runs the generic cron prompt SEA.
    command = slash_command_task(prompt)
    sea_path = PROMPT_SEA_PATH if command is None else command[1]
    name = script_name(str(sea_path))
    task = PROMPT_PREAMBLE + run_context(job) + "\n\n" + (
        prompt if command is None else command[0]
    )
    options: dict[str, Any] = {}
    if run_dir != scratch_dir:
        options["work_dir"] = str(run_dir)
    plan = plan_run_agent(
        str(scratch_dir), task, agent=str(sea_path), model=str(job.get("model_name") or ""),
        options=json.dumps(options),
    )
    if isinstance(plan, str):
        return "error", plan
    # The scheduler waits for the run without a bound, so none is
    # recorded as the run's timeout (the plan holds ``run_agent``'s).
    plan["timeout"] = None
    # The job itself, not the ``run_agent`` tool's text: a run that ends
    # with an error (a lost connection) keeps the task id the daemon
    # named on the job, where the text never carries it.
    run = new_agent_job(plan["name"], plan, None)
    try:
        launch_agent_job(run)
        join_agent_job(run, None)
        reply = run.result
    except BaseException as exc:
        # The wait was interrupted (a Stop, Ctrl-C under the CLI, whose
        # exit would abandon the job's thread before it sent the stop):
        # the sub-task is stopped and its end awaited, bounded, before
        # the caller removes the scratch directory it runs in.
        reply = kill_agent_job(run)
        if run.thread.is_alive() or may_still_run(run.outcome, name):
            raise UnresolvedRunError(
                f"prompt job was interrupted; the stop was not confirmed, so the task "
                f"may still be running in {run_dir} (its scratch directory "
                f"{scratch_dir} is kept): {reply}",
                run.task_id,
            ) from exc
        raise
    finally:
        # Nothing else ever collects an ownerless job from the registry.
        forget_agent_job(run)
        job["last_task_id"] = run.task_id
    if may_still_run(reply, name):
        raise UnresolvedRunError(
            f"prompt job lost its connection to the daemon, so the task may still be "
            f"running in {run_dir} (its scratch directory {scratch_dir} is kept): {reply}",
            run.task_id,
        )
    if reply.startswith("Error:"):
        return "error", reply
    result = yaml.safe_load(reply)
    if not isinstance(result, dict):
        return "error", f"unexpected run_agent reply: {reply}"
    return _run_outcome(str(result.get("summary") or ""), bool(result.get("success")))


def _proc_descendants(root_pid: int) -> set[int]:
    """Best-effort set of live descendant pids of *root_pid*.

    Walks ``/proc`` (Linux) building the parent→children map from each
    process's ``stat`` ppid field, then collects the transitive
    children of *root_pid*.  Returns an empty set on platforms without
    ``/proc`` (macOS/BSD) and for pids that raced away mid-scan.

    Args:
        root_pid: The pid whose descendants to collect.

    Returns:
        The pids of every currently visible descendant of *root_pid*.
    """
    children: dict[int, list[int]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return set()
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as fp:
                data = fp.read()
        except OSError:
            continue
        # The ppid is the second field after the ")" that closes the
        # (possibly space/paren-containing) command name.
        fields = data.rpartition(b")")[2].split()
        if len(fields) >= 2:
            children.setdefault(int(fields[1]), []).append(int(name))
    descendants: set[int] = set()
    stack = [root_pid]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in descendants:
                descendants.add(child)
                stack.append(child)
    return descendants


def _parent_pid(proc_dir: int) -> int | None:
    """Return the parent pid of the process whose ``/proc`` directory *proc_dir* is open on.

    Read through the descriptor, the answer is that process's, whoever
    has its pid by now.

    Args:
        proc_dir: A descriptor of the process's ``/proc/<pid>`` directory.

    Returns:
        The parent's pid, or ``None`` once the process was reaped.
    """
    try:
        with open(f"/proc/self/fd/{proc_dir}/stat", "rb") as fp:
            # The ppid, as :func:`_proc_descendants` reads it.
            return int(fp.read().rpartition(b")")[2].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def _pin_descendants(shell_pid: int, candidates: set[int], pinned: dict[int, int]) -> list[int]:
    """Open the ``/proc`` directory of each of *candidates* and tell the shell's descendants.

    A pid is a number, a stranger's as soon as the process that had it
    is reaped.  Its open ``/proc/<pid>`` directory is that one process
    for good: what is read and signalled through it is that process or
    none.  A process is a descendant when the parent read through its
    directory is the shell, whose pid is its own until it is reaped, or
    a descendant whose directory, opened before that read, still
    answered after it.

    Args:
        shell_pid: The command's shell, not reaped yet.
        candidates: The pids :func:`_proc_descendants` found under it.
        pinned: Receives the descriptor of every directory opened, by
            pid, for the caller to close.

    Returns:
        The pids in *pinned* whose process descends from the shell, each
        after its parent's.
    """
    for pid in candidates:
        with contextlib.suppress(OSError):  # it ended meanwhile, or no descriptor is left
            # Opened and stored by one C call: a Stop raised as ``os.open`` returns
            # finds the descriptor in *pinned*, which the caller closes.
            pinned.update(
                zip((pid,), map(os.open, (f"/proc/{pid}",), (os.O_RDONLY | os.O_DIRECTORY,)))
            )
    descendants: dict[int, None] = {}  # a set that keeps the order its pids were found in
    found = True
    while found:
        found = False
        for pid in pinned.keys() - descendants.keys():
            parent = _parent_pid(pinned[pid])
            if parent == shell_pid or (
                parent in descendants and _parent_pid(pinned[parent]) is not None
            ):
                descendants[pid] = None
                found = True
    return list(descendants)


def _kill_pinned(pid: int, proc_dir: int) -> None:
    """SIGKILL the process whose ``/proc`` directory *proc_dir* is open on.

    Through the descriptor (``pidfd_send_signal``), the signal reaches
    that process or none.  Where there is no such call (a Python built
    without it, a kernel before Linux 5.1, a sandbox that refuses it)
    *pid* is signalled right after the descriptor showed that it is
    still that process's, which shortens the time in which the number
    could pass to a stranger and does not end it.

    Args:
        pid: The process's pid when *proc_dir* was opened.
        proc_dir: A descriptor of its ``/proc/<pid>`` directory.
    """
    if sys.platform != "linux":  # pragma: no cover — only Linux's /proc pins a process
        return
    try:
        signal.pidfd_send_signal(proc_dir, SIGKILL)
    except ProcessLookupError:  # already dead
        pass
    except (AttributeError, OSError):  # pragma: no cover — no pidfd_send_signal here
        if _parent_pid(proc_dir) is not None:
            with contextlib.suppress(OSError):
                os.kill(pid, SIGKILL)


def _kill_command_tree(proc: subprocess.Popen, mark: str) -> None:
    """Best-effort kill of a timed-out or interrupted command's whole process tree.

    POSIX: kills the command's own process group (every ordinary
    foreground/background descendant), then — because a descendant that
    called ``setsid`` or daemonized lives in a NEW group the ``killpg``
    misses — kills the descendants ``/proc`` shows by parent chain, each
    through its open ``/proc`` directory (:func:`_pin_descendants`): a
    pid is not signalled, nor a group named for one, because a
    descendant that ended since has left its pid to a stranger.  A
    parent is killed before its children: a shell that saw the command
    it waited for die would start its next one before its own signal
    arrived.
    Descendants are pinned BEFORE the group kill: once the shell dies
    its orphans re-parent to init and the chain is lost (which is also
    why a second scan would find nothing).  The chain does not lead to
    the ``setsid`` child of a shell that has already exited (the output
    pipes it inherited keep the run open until the timeout), nor to a
    process an escapee starts mid-kill: those are found by the run's
    mark in their environment
    (:func:`~kiss.core.processes.kill_env_marked`), killed until a sweep
    finds none.  Residual limitation (documented, not guaranteed): a
    descendant that left the group and the chain and dropped the mark
    (``env -i``) can still escape.  So can any descendant that left the
    group on a POSIX system without ``/proc`` (macOS, BSD) unless ``ps``
    shows its environment: there is no parent chain to walk there, and
    under System Integrity Protection macOS hides the environment of
    its own programs (``sh``, ``bash``, ``sleep``, ``perl``), mark
    included.

    A shell that was reaped is not signalled, and neither is its group
    or parent chain: its pid may be a stranger's by now
    (:func:`~kiss.core.processes.pid_handed_on`).  The wait does not
    reap a shell that has exited (:func:`_communicate`), so the group
    it left behind is still killed by its id; only a spawn that a Stop
    cut short has reaped the shell, after killing its group
    (:func:`~kiss.core.processes.start_process_group`).

    Windows: :func:`kill_process_group` runs ``taskkill /T /F`` on the
    shell's pid (kills the process tree Windows tracks), then
    ``proc.kill()`` as a fallback; a descendant that detached from the
    tree is not covered.

    Args:
        proc: The command's shell process (session leader on POSIX,
            direct child on Windows).
        mark: The variable :func:`_run_command_job` put in the
            command's environment.
    """
    if not pid_handed_on(proc):
        if os.name == "nt":  # pragma: no cover — Windows CI is not available here
            with contextlib.suppress(OSError):  # group already gone
                kill_process_group(proc.pid, SIGKILL)
            proc.kill()
            return
        pinned: dict[int, int] = {}
        try:
            survivors = _pin_descendants(proc.pid, _proc_descendants(proc.pid), pinned)
            with contextlib.suppress(OSError):  # group already gone
                kill_process_group(proc.pid, SIGKILL)
            for pid in survivors:
                _kill_pinned(pid, pinned[pid])
        finally:
            for proc_dir in pinned.values():
                os.close(proc_dir)
    kill_env_marked(f"{mark}=1")


class _HostStopping(KeyboardInterrupt):
    """The Stop a run gets from :func:`stop_scheduler_thread`: its host is about to exit.

    Handled as the daemon's Stop, a ``KeyboardInterrupt``, by every
    handler of one but a command job's, which ends the command's own
    process group and no more (:func:`_kill_command_group`).
    """


def _kill_command_group(proc: subprocess.Popen) -> None:
    """Kill the process group a command was started in, as its host exits.

    The host ends what it started, as it ends the shells of its terminal
    tabs, and leaves what moved to a session or group of its own, which
    :func:`_kill_command_tree` hunts down for a run that timed out or
    was stopped: an installer run by a job restarts this very daemon
    from a session of its own (``install.sh`` re-executes itself in one
    to outlive the daemon it stops), and killed with the job it would
    leave the daemon down.  A shell that has exited still leads its
    group: its pid names no other until it is reaped, which the wait
    leaves to its caller (:func:`_communicate`).

    Args:
        proc: The command's shell process, leader of its group.
    """
    if not pid_handed_on(proc):  # a reaped shell's pid may be a stranger's by now
        with contextlib.suppress(OSError):  # group already gone
            kill_process_group(proc.pid, SIGKILL)


#: The longest :func:`_reap_killed_command` waits for a killed command.
_REAP_SECONDS = 5.0


def _reap_killed_command(proc: subprocess.Popen) -> None:
    """Close *proc*'s pipes and reap it after :func:`_kill_command_tree`, bounded.

    The output of a killed command is dropped, so nothing more is read:
    a straggler that survived the best-effort tree kill may hold the
    pipes open, and ``communicate`` fails on a ``Popen`` whose first
    ``communicate`` an interrupt ended as it began (it is marked as
    communicating before it has set that up).  On Windows
    ``communicate`` reads each pipe in a thread of its own, which closes
    it at the end of the output; a close here would wait for that read,
    and so for the straggler.  Such a pipe is left to its thread, which
    gets the bound to finish; one that is not alive has finished or,
    its start cut short by the interrupt, is yet to read.  The shell is
    killed, so the wait is short and the ``Popen`` does not linger as a
    zombie; the bound is for a wait that an interrupt left locked.
    """
    deadline = time.monotonic() + _REAP_SECONDS
    for name in ("stdout", "stderr"):
        reader: threading.Thread | None = getattr(proc, f"{name}_thread", None)
        if reader is None:
            getattr(proc, name).close()
        elif reader.is_alive():
            reader.join(max(deadline - time.monotonic(), 0.0))
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=max(deadline - time.monotonic(), 0.0))


#: The longest ``_communicate`` leaves the calling thread inside one
#: wait, i.e. how late a Stop can land in it.
_STOP_POLL_SECONDS = 0.1

#: The pause between two looks at a shell that closed its pipes and has
#: not exited (:func:`_communicate`): no descriptor announces the exit.
_EXIT_POLL_SECONDS = 0.01


#: Bytes of a command's stdout, and of its stderr, held in memory while it
#: runs; what is written past them waits in a temporary file
#: (:func:`_communicate`).
_SPOOL_BYTES = 1 << 20


def _communicate(proc: subprocess.Popen, timeout: float) -> tuple[IO[str], IO[str]]:
    """Read *proc*'s output until its pipes close and it has exited, in short slices.

    As ``proc.communicate(timeout=timeout)``, with two differences.  A
    quiet child leaves one ``communicate`` asleep in its selector for
    the whole *timeout* (ten minutes by default), and the runner's Stop,
    an exception injected at the next bytecode boundary of the thread,
    stays pending until then: each slice here returns to bytecode.  And
    ``communicate`` reaps a shell that has exited as a
    ``KeyboardInterrupt`` passes through it, after which the shell's
    pid, the id of its process group, may be a stranger's, and the
    children it left in that group, holding the pipes, can no longer be
    killed by it (:func:`~kiss.core.processes.pid_handed_on`).  On
    POSIX the pipes are therefore read here and the exit is only
    watched (:func:`~kiss.core.processes.exited_unreaped`): the shell is the caller's to reap,
    after its last signal to the group.
    Windows keeps the pid of a child that was waited for and has no
    selector for pipes, so ``communicate`` it is there, a slice's
    ``TimeoutExpired`` retried while the budget lasts.

    The output is spooled (:data:`_SPOOL_BYTES`), not collected in
    memory: the stderr of a command that succeeds is never read, and a
    build's log of any length costs the scheduler's process no more
    than the spool.

    Args:
        proc: The running command, its pipes in text mode.
        timeout: Seconds the command may run.

    Returns:
        The command's ``(stdout, stderr)`` as text files to read from
        their start, the caller's to close.

    Raises:
        subprocess.TimeoutExpired: The command outlived *timeout*.
    """
    deadline = time.monotonic() + timeout
    if os.name == "nt":  # pragma: no cover — Windows CI is not available here
        while True:
            remaining = deadline - time.monotonic()
            try:
                out, err = proc.communicate(timeout=min(_STOP_POLL_SECONDS, max(remaining, 0.0)))
                return io.StringIO(out), io.StringIO(err)
            except subprocess.TimeoutExpired:
                if remaining <= _STOP_POLL_SECONDS:
                    raise
    with contextlib.ExitStack() as spools, selectors.DefaultSelector() as reading:
        output: dict[Any, Any] = {
            pipe: spools.enter_context(tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES))
            for pipe in (proc.stdout, proc.stderr)
        }
        for pipe in output:
            reading.register(pipe, selectors.EVENT_READ)
        while reading.get_map() or not exited_unreaped(proc):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, timeout)
            # With no pipe left to read, the select is the pause before the next look.
            poll = _STOP_POLL_SECONDS if reading.get_map() else _EXIT_POLL_SECONDS
            for key, _ in reading.select(min(remaining, poll)):
                chunk = os.read(key.fd, 32768)
                output[key.fileobj].write(chunk)
                if not chunk:
                    reading.unregister(key.fileobj)
        spools.pop_all()  # the caller's from here: closed above on a timeout or a Stop
    texts = []
    for pipe, spool in output.items():
        pipe.close()
        spool.seek(0)
        # Decoded, and its newlines translated, as the pipe's text mode reads it.
        texts.append(io.TextIOWrapper(spool, encoding=pipe.encoding, errors=pipe.errors))
    return texts[0], texts[1]


def _command_path() -> str:
    """Return the ``PATH`` a command job runs with.

    The scheduler's own search path, then the scripts folder of its
    interpreter: the channel CLIs a gateway job runs (``kiss-slack``,
    see :func:`gateway_command`) are console scripts of the environment
    the scheduler runs in, and a daemon started by its full path has
    that folder on no ``PATH``.  The folder comes last, so a program the
    scheduler's ``PATH`` already finds is still the one that runs.
    """
    return os.pathsep.join(
        [os.environ.get("PATH") or os.defpath, sysconfig.get_path("scripts")]
    )


def _run_command_job(
    job: dict[str, Any], run_dir: Path, timeout: float,
) -> tuple[str, str | None]:
    """Run a no-LLM command job (Hermes "no_agent" mode).

    The command runs under the same shell as the agent's ``Bash`` tool
    (``sh`` on POSIX, Git bash on Windows; see
    :func:`~kiss.agents.sorcar.useful_tools._popen_kwargs`) and reaches
    it as that tool's does
    (:func:`~kiss.agents.sorcar.useful_tools._with_env`), in its own
    process group with an empty stdin, and a timeout — or an interrupt of the calling
    thread, which is re-raised — kills the WHOLE process tree, not
    just the shell; see :func:`_kill_command_tree` for the exact
    guarantees and residual limitations per platform.  The stop of the
    scheduler's host is the one interrupt that kills the command's own
    process group and no more (:func:`_kill_command_group`).  Its environment
    says it is a cron run (``KISS_CRON_JOB=1``,
    :data:`~kiss.agents.sorcar.daemon_client.CRON_JOB_ENV`): a task the
    command starts through :func:`~kiss.agents.sorcar.daemon_client.run`
    is recorded as one.  Its ``PATH`` also reaches this interpreter's
    console scripts (:func:`_command_path`).

    Args:
        job: The job dict (uses ``command``).
        run_dir: The command's working directory (see
            :func:`_job_work_dir`).
        timeout: Maximum runtime in seconds before the command's
            process tree is killed (see :func:`_command_timeout`).

    Returns:
        ``(status, text)``: ``("silent", None)`` when the command
        succeeds with empty output, ``("ok", stdout)`` on success, and
        ``("error", output)`` on non-zero exit or timeout.
    """
    from kiss.agents.sorcar.daemon_client import CRON_JOB_ENV

    # A variable no other process has: the kill finds by it the
    # descendants that left the command's process group and parent chain.
    mark = f"KISS_CRON_RUN_{uuid.uuid4().hex}"
    # The Popen is held from before the spawn, which runs inside the
    # ``try``: a Stop raised as the spawning call returns reaches the
    # handler with the child in hand (see :func:`start_process_group`).
    proc: subprocess.Popen[str] = object.__new__(subprocess.Popen)
    try:
        try:
            # The command sees the state directory this daemon uses (the
            # brand's default unless KISS_HOME already overrides it), so a
            # script it runs with another interpreter reads and writes the
            # same files.  It is also told that it is a cron run, so a task
            # such a script starts on the daemon gets a cron row.  Its stdin
            # is empty: nobody answers an unattended command, and the
            # scheduler's own stdin (a terminal, the pipe of the daemon's
            # launcher) is not the command's to read.
            start_process_group(
                proc,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(run_dir),
                **_with_env(_popen_kwargs(str(job["command"])), {
                    **child_environ(),
                    "PATH": _command_path(),
                    "KISS_HOME": str(machine_home()),
                    CRON_JOB_ENV: "1",
                    mark: "1",
                }),
            )
            stdout, stderr = _communicate(proc, timeout)
        except subprocess.TimeoutExpired:
            _kill_command_tree(proc, mark)
            _reap_killed_command(proc)
            return "error", f"command timed out after {timeout:g}s"
    except BaseException as stop:
        # The thread was interrupted (the daemon's Stop of the cron
        # agent's task while ``cron_job("run_now")`` runs the job,
        # Ctrl-C under ``kiss-cron --run``, or under ``--tick`` and
        # ``--daemon`` through :func:`_stop_runs`, or the stop of the
        # scheduler's host): the command sits in its own
        # process group, so without this it would run on unattended
        # from a scratch directory ``_execute_job`` is about to remove.
        # The timeout's handler is inside this one: an interrupt raised
        # while it kills must not end the kill.  Both ``try`` lines come
        # before the spawn: no handler covers the line of a ``try``
        # itself, were one to follow the spawn.  A command that started
        # is killed even when its shell has exited: the wait does not
        # reap the shell (:func:`_communicate`), so the group it left
        # behind is still killed by its id.
        if getattr(proc, "pid", None) is not None:
            if isinstance(stop, _HostStopping):
                _kill_command_group(proc)
            else:
                _kill_command_tree(proc, mark)
            _reap_killed_command(proc)
        raise
    # The shell has exited: reaped here, past the handlers that signal its group by its pid.
    proc.wait()
    with stdout, stderr:
        output = stdout.read().strip()
        if proc.returncode != 0:
            detail = (output + "\n" + stderr.read().strip()).strip()
            return "error", f"command exited {proc.returncode}: {detail}"
    if not output:
        return "silent", None
    return "ok", output


#: The fields of a job that say what a run does and when.  An edit of one
#: of them (:func:`_update`) while a run is in flight makes that run the
#: old job's: its outcome is not recorded on the edited job (the claim of
#: a task it left running is: :func:`_claimed_task_id`).
TASK_KEYS = ("prompt", "command", "schedule")

#: Suffix of the file ``<job id>.running_task_id`` in a kept run directory,
#: which holds the id of the task that may still be running there: the
#: job's claim when the run's process exits before the store has it.
_CLAIM_SUFFIX = ".running_task_id"


def _execute_job(job: dict[str, Any]) -> None:
    """Execute one job, deliver its result, and record the outcome.

    The run gets a fresh private scratch directory under
    :func:`_runs_dir` — its working directory for a command job, the
    daemon session's ``work_dir`` for a prompt job (unless the job
    names its own ``work_dir`` or is an ``in_chat`` job, see
    :func:`_job_work_dir`) — so jobs running concurrently never share
    one; the directory is removed when the run ends, whatever the
    outcome, so stale run directories never accumulate.  The one
    exception is a prompt job whose task may still be running (an
    interrupted run whose stop the daemon never confirmed, a daemon
    connection lost while the task ran): the task may still use the
    directory, so it is kept and its path reported, and the task's row
    id is kept in it and on the job as ``running_task_id`` so that the
    job is not launched again while that task runs
    (:func:`_claimed_task_id`); the directory goes once that task's row
    has ended (:func:`_live_claims`).

    Never raises: failures are recorded in the job's ``last_status`` /
    ``last_summary`` fields (a damaged store is logged and left as it
    is; the run's output file still holds the result).  Errors are
    still delivered (so the user learns the automation broke), silent
    results are not.  Two more fields are recorded with them:
    ``last_finished_at``, when the outcome was recorded (``last_run_at``
    is the start of the last scheduled run, which a "run now" leaves
    alone), and ``last_task_id``, the daemon task of a prompt job's run
    (the chat the Schedule panel links the outcome to), ``""`` for a
    command job's and for a run that ended before the daemon named a
    task.

    Prompt jobs are submitted to the kiss-web daemon whose endpoint
    file :func:`start_scheduler_thread` recorded (standard resolution
    — ``KISS_SORCAR_LOCAL``, then ``$KISS_HOME/sorcar-local.json`` —
    when none was recorded, e.g. under ``kiss-cron --tick``).

    Args:
        job: The job dict to execute.  It is not changed: the run
            notes its task on a copy of its own, because a tick whose
            other due job could not start saves this dict again while
            the job runs (:func:`_launch_or_record`).
    """
    is_command = bool(str(job.get("command", "")).strip())
    # The watermark a successful run leaves for the next run's window:
    # its own start (``last_run_at`` is unset on a "run now").
    started = time.time()
    work_dir: Path | None = None
    keep_work_dir = False
    running_task_id = ""
    # The run names its own task (_run_prompt_job): the last run's is
    # not this one's.  On a copy: the caller's dict is a tick's to save.
    job = {**job, "last_task_id": ""}
    text: str | None
    try:
        # Inside the try: a scratch directory that cannot be created (a
        # file in the way of the runs directory, a read-only or full
        # disk), a command job's malformed stored timeout, or an in_chat
        # directory that cannot be created, is recorded as the run's
        # error like any other failure (and the scratch directory still
        # removed).
        _runs_dir().mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix=f"{job['id']}-", dir=_runs_dir()))
        run_dir = _job_work_dir(job, work_dir)
        problem = (
            None
            if is_command
            else connector_problem(
                str(job.get("prompt", "")), bool(job.get("in_chat")),
                str(job.get("last_summary") or "") if job.get("last_status") == "error" else "",
            )
        )
        if problem is not None:
            status, text = "error", problem
        elif is_command:
            status, text = _run_command_job(job, run_dir, _command_timeout(job))
        else:
            status, text = _run_prompt_job(job, work_dir, run_dir)
    except UnresolvedRunError as e:
        # Raised only by _run_prompt_job when its task may still be
        # running (any other ``TimeoutError`` is an ordinary error,
        # below): the scratch directory is kept, as the error says.
        keep_work_dir = True
        running_task_id = e.task_id
        status, text = "error", str(e)
        if running_task_id and work_dir is not None:
            # Durable before the delivery and the wait for the store lock
            # below, where an exiting ``kiss-cron`` abandons this thread.
            try:
                atomic_write_text(work_dir / f"{job['id']}{_CLAIM_SUFFIX}", running_task_id)
            except (OSError, ValueError) as exc:
                logger.warning("cron job %r: claim not kept in %s: %s", job["id"], work_dir, exc)
    except Exception as e:
        logger.error("Cron job %s failed: %s", job["id"], e, exc_info=True)
        status, text = "error", f"{type(e).__name__}: {e}"
    finally:
        if work_dir is not None and not keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)
    notes: list[str] = []
    repeated = status != "ok" and _same_failure(job, text)
    streak = int(job.get("failure_streak") or 0) + 1 if repeated else 0
    if repeated:
        # The run failed the same way as the last one (an expired
        # connector, a dead host): the user has the message already,
        # so it is not delivered again.  The job keeps its schedule.
        notes = [f"repeat of the previous failure ({streak}): not delivered again"]
        logger.warning("Cron job %s: %s", job["id"], notes[0])
    elif text is not None:
        try:
            notes = _deliver(job, text)
        except Exception as e:
            logger.error("Cron delivery for %s failed: %s", job["id"], e, exc_info=True)
            notes = [f"error: delivery failed: {e}"]
    # Retire an until_delivered poll only when the news actually reached
    # every requested target: a delivery error keeps the job alive so
    # the next tick tries again.
    delivered = (
        text is not None and status == "ok"
        and not any(note.startswith("error") for note in notes)
    )
    with _jobs_lock(blocking=True):
        try:
            jobs = load_jobs(strict=True)
        except ValueError as exc:
            logger.warning("cron job %r: outcome not recorded: %s", job["id"], exc)
            return
        for stored in jobs:
            if stored["id"] == job["id"]:
                # Edited or not, the job is the task's that may still be
                # running in its directory (:func:`_claimed_task_id`).
                if running_task_id:
                    stored["running_task_id"] = running_task_id
                else:
                    stored.pop("running_task_id", None)
                if any(stored.get(key) != job.get(key) for key in TASK_KEYS):
                    # The job was edited while it ran: the outcome is the
                    # old task's (its output is in the job's log), not
                    # the new one's, which has yet to run.
                    logger.warning(
                        "cron job %s was edited while it ran: the run's outcome is not "
                        "recorded on the edited job", job["id"],
                    )
                    break
                stored["last_status"] = status
                stored["last_summary"] = (text or "")[:MAX_STORED_SUMMARY_CHARS]
                stored["last_finished_at"] = time.time()
                stored["last_task_id"] = running_task_id or job["last_task_id"]
                stored["last_delivery"] = notes
                stored["failure_streak"] = streak
                if status == "silent" or delivered:
                    # The watermark the next run's window starts at: a
                    # deliberate ``[SILENT]`` (nothing to report) or a
                    # result every target received.  A failed attempt
                    # covers nothing (see run_context), and neither does
                    # a result a target did not get: the retry must
                    # report the same news again, not only what is newer.
                    stored["covered_until"] = started
                if delivered and stored.get("until_delivered"):
                    # A "notify me when ..." poll has done its job.
                    stored["enabled"] = False
                    stored["next_run_at"] = None
        save_jobs(jobs)


def _task_unfinished(task_id: str) -> bool:
    """Return whether the ``task_history`` row *task_id* exists and is not finished."""
    return bool(
        task_id and persistence.task_start_ms(task_id) and not persistence.task_end_ms(task_id)
    )


def _live_claims() -> dict[str, list[str]]:
    """Return the task ids the kept run directories claim, by job id; remove the ended ones.

    A kept run directory (:func:`_execute_job`) is left to the task that
    may still be running in it: once that task's row is finished or
    gone nothing uses it any more, and it is removed here, whatever
    became of its job (paused, edited, removed).  A directory without a
    claim file is never touched: it is a run's in progress (or one kept
    for a task the daemon never named, which nothing can tell over).
    """
    claims: dict[str, list[str]] = {}
    for claim in _runs_dir().glob(f"*/*{_CLAIM_SUFFIX}"):
        # The run directory is ``<job id>-<mkdtemp suffix>``, the suffix
        # without a ``-``: a run's own file of the suffix is no claim.
        job_id = claim.parent.name.rpartition("-")[0]
        if claim.name != f"{job_id}{_CLAIM_SUFFIX}":
            continue
        try:
            task_id = claim.read_text("utf-8")
        except (OSError, ValueError):  # removed meanwhile, or not text
            continue
        if _task_unfinished(task_id):
            claims.setdefault(job_id, []).append(task_id)
        else:
            shutil.rmtree(claim.parent, ignore_errors=True)
    return claims


def _claimed_task_id(job: dict[str, Any], claims: dict[str, list[str]]) -> str:
    """Return the id of *job*'s daemon task that may still be running, else ``""``.

    A prompt run that ended without its task's terminal status (a stop
    the daemon never confirmed, a daemon connection lost) left the
    task's row id in its kept run directory (:data:`_CLAIM_SUFFIX`) and
    then on the job as ``running_task_id`` (:func:`_execute_job`);
    the job is not launched again, by a tick or a "run now", while that
    ``task_history`` row is unfinished, so it never overlaps its own
    task.  The claim ends when the row is finished (the task's final
    save, or the daemon's orphan recovery after a restart) or gone.

    Args:
        job: The stored job record.
        claims: The claims of the kept run directories (:func:`_live_claims`).
    """
    stored = str(job.get("running_task_id") or "")
    if _task_unfinished(stored):
        return stored
    return next(iter(claims.get(job["id"], [])), "")


def _running_elsewhere(job_id: str) -> bool:
    """Return whether a run of the job *job_id* is in progress in another process.

    Probed by the job's run lock (:func:`_job_run_lock`), which a run in
    this process holds too: the callers ask about a job that their own
    registry (:data:`_running`) does not show running.

    Args:
        job_id: The job's id.
    """
    with _job_run_lock(job_id) as free:
        return not free


def running_job_ids() -> set[str]:
    """Return the ids of the jobs this process is currently running.

    Also prunes finished threads from the registry.

    Returns:
        The ids of every job whose run thread is still alive: of the
        owner's jobs, or of the jobs of the guest this code runs for
        (:func:`_run_key`).
    """
    ctx = user_context.current()
    with _running_lock:
        for key in [key for key, thread in _running.items() if not thread.is_alive()]:
            del _running[key]
        if ctx is None:
            return {key for key in _running if isinstance(key, str)}
        return {key[1] for key in _running if isinstance(key, tuple) and key[0] == ctx.user}


def _disable_malformed(job: dict[str, Any], error: Exception) -> None:
    """Disable *job* in place because its next run cannot be computed.

    The job stays in the store with its ``next_run_at``, and the error
    in ``last_summary`` tells the user why it stopped.

    Args:
        job: The stored job.
        error: Why its schedule or next run could not be read.
    """
    logger.error("Disabling malformed cron job %s: %s", job.get("id"), error)
    job["enabled"] = False
    job["last_status"] = "error"
    job["last_summary"] = f"disabled: malformed job: {error}"
    job["last_finished_at"] = time.time()
    job["last_task_id"] = ""


def tick(
    now: float | None = None, wait: bool = True, stop: threading.Event | None = None,
) -> int:
    """Run one scheduler pass: launch every due job.

    Takes a non-blocking ``flock`` on the job store (a tick that finds
    another tick or a tool edit mid-selection exits immediately —
    selection takes milliseconds, so the next tick catches up),
    selects due jobs, advances their ``next_run_at`` (disabling
    one-shots) BEFORE running so the same occurrence can never
    double-fire, starts every due job in its own thread and its own
    scratch directory (see :func:`_execute_job`) so simultaneous jobs
    run concurrently, and releases the lock.  A malformed job (bad
    ``next_run_at`` or schedule) is disabled and skipped instead of
    aborting the tick.

    A repeating job whose occurrence passed more than
    :data:`MISSED_RUN_GRACE_SECONDS` ago is missed, not late: the tick
    advances its ``next_run_at`` from now without running it and logs
    a warning, so a scheduler starting after downtime (a daemon
    restart by ``install.sh``, a machine asleep overnight) never fires
    every missed daily job at once.  A one-shot still runs, once,
    however late.

    A job still running from a previous tick of this process (see
    :data:`_running`) is not due: the tick leaves it untouched (its
    ``next_run_at`` stays in the past) and starts only the other due
    jobs, so it runs again on the first tick after it finishes — within
    the grace window — instead of overlapping itself.  A due job that
    another process is running, by the run lock that process holds
    (:func:`_running_elsewhere`), is left untouched the same way; the
    lock ends with a process that dies mid-run (a one-shot it had
    claimed is not retried: its occurrence was consumed).  So is a job
    whose last run's daemon task may still be running
    (:func:`_claimed_task_id`), until that task's row is finished, when
    the claim is dropped from the store.

    Args:
        now: Current time in epoch seconds; ``None`` uses the clock.
        wait: Whether to block until every launched job has finished
            (the ``kiss-cron --tick`` CLI).  The scheduler loop passes
            ``False`` so a long job never delays the next tick.
        stop: The stop event of the scheduler this is a pass of.  Once
            it is set the pass claims and starts nothing: the stop of a
            scheduler waits a bounded time for the pass it finds at work
            (:func:`stop_scheduler_thread`), and a pass that a stalled
            read holds for longer is nobody's to stop afterwards.

    Returns:
        The number of jobs launched (``0`` when another tick holds the
        lock).
    """
    now = time.time() if now is None else now
    with _jobs_lock(blocking=False) as held:
        if not held:
            return 0
        # Lenient is safe here: a damaged store reads as [], so nothing is
        # due or changed and neither save_jobs below runs.
        jobs = load_jobs()
        running = running_job_ids()
        claims = _live_claims()
        due = []
        changed = False
        for job in jobs:
            if not job.get("enabled"):
                continue
            try:
                if not isinstance(job["id"], str):
                    # No step can name it: the run lock of ``7`` is that of ``"7"``.
                    raise TypeError(f"id {job['id']!r} is not text")
                if job["id"] in running or _claimed_task_id(job, claims):
                    continue
                if job.pop("running_task_id", None):
                    changed = True
                overdue = now - float(job["next_run_at"])
                if not math.isfinite(overdue):
                    # NaN is neither early nor late: it would run now.
                    raise ValueError(f"next_run_at {job['next_run_at']!r} is no time")
                if overdue < 0 or _running_elsewhere(job["id"]):
                    continue
                next_run = (
                    None
                    if job.get("one_shot")
                    else compute_next_run(str(job["schedule"]), now)
                )
                if overdue > MISSED_RUN_GRACE_SECONDS and not job.get("one_shot"):
                    logger.warning(
                        "kiss-cron: skipping the run of %r (%s) due %s ago, past "
                        "the %s grace window; next run at %s",
                        # A guest's job is named in the guest's store alone.
                        "a guest's job" if guest.active() else job.get("name"), job["id"],
                        timedelta(seconds=int(overdue)),
                        timedelta(seconds=MISSED_RUN_GRACE_SECONDS),
                        format_schedule_time(next_run) if next_run else "never",
                    )
                    job["next_run_at"] = next_run
                    changed = True
                    continue
            except (TypeError, ValueError, KeyError, OverflowError) as e:
                _disable_malformed(job, e)
                changed = True
                continue
            job["previous_run_at"] = job.get("last_run_at")
            job["last_run_at"] = now
            job["next_run_at"] = next_run
            if job.get("one_shot"):
                job["enabled"] = False
            due.append(job)
            changed = True
        # The claim of the occurrence (advanced ``next_run_at``, disabled
        # one-shot) is persisted BEFORE anything runs: a store that
        # cannot be written launches nothing, so a job never runs twice
        # for one occurrence.  Claimed and launched under the lock a
        # stopping host marks itself under (:func:`_host_stopping`):
        # once its stop has looked for the runs to end, nothing is
        # claimed (the occurrence stays due for the next scheduler) or
        # started.
        with _running_lock:
            if _host_stopping() or (stop is not None and stop.is_set()):
                return 0
            if changed:
                save_jobs(jobs)
            # Launched while holding the store lock: a job that finishes
            # instantly merely waits for it before recording its outcome,
            # and a job that cannot start is recorded as such before the
            # lock is released.  One failed launch does not cost the others.
            threads = [thread for thread in map(_launch_or_record, due) if thread is not None]
        if len(threads) < len(due):
            save_jobs(jobs)
    if wait:
        for thread in threads:
            thread.join()
    return len(threads)


def _check_interval(seconds: float) -> None:
    """Refuse a scheduler interval that is no pause ``Event.wait`` can take.

    The loop's one pause is ``stop_event.wait(interval)``: 0 or less made
    it run passes back to back, and nan, inf or anything above
    ``threading.TIMEOUT_MAX`` raised out of it after the first pass.

    Raises:
        ValueError: When *seconds* is not in ``(0, threading.TIMEOUT_MAX]``.
    """
    if not 0 < seconds <= threading.TIMEOUT_MAX:  # also false for nan
        raise ValueError(
            f"the interval must be above 0 and at most {threading.TIMEOUT_MAX:g} seconds"
        )


def run_scheduler(
    stop_event: threading.Event,
    interval: float = DEFAULT_TICK_INTERVAL_SECONDS,
) -> None:
    """Run the scheduler loop until *stop_event* is set.

    Ticks immediately, then every *interval* seconds.  Ticks do not
    wait for the jobs they launch (``tick(wait=False)``): a long run
    never delays the next tick, which starts the other due jobs and
    leaves the still-running one alone.  A failing tick is logged and
    never stops the loop.  Where the machine has guests, each pass
    starts their due jobs as well (:func:`_tick_guests`).

    Args:
        stop_event: Setting this event stops the loop (the wait
            between ticks returns early; jobs already launched run on
            in their own daemon threads, which
            :func:`stop_scheduler_thread` stops).
        interval: Seconds between scheduler passes
            (:func:`_check_interval`).

    Raises:
        ValueError: When *interval* is no pause the loop can wait.
    """
    _check_interval(interval)
    while not stop_event.is_set():
        try:
            ran = tick(wait=False, stop=stop_event)
            if ran:
                logger.info("kiss-cron: launched %d job(s)", ran)
        except Exception as e:
            logger.error("Scheduler tick failed: %s", e, exc_info=True)
        try:
            _tick_guests(stop_event)
        except Exception as e:
            logger.error("Scheduler tick of the guests' jobs failed: %s", e, exc_info=True)
        stop_event.wait(interval)


class SchedulerStop(threading.Event):
    """The stop event of a scheduler thread, which also remembers that thread and its host.

    Returned by :func:`start_scheduler_thread`; :func:`stop_scheduler_thread`
    joins :attr:`thread` after setting the event.  :attr:`loop` is the
    event loop the scheduler was started on, the kiss-web daemon's serve
    loop, whose handlers can ask for a run (:func:`start_job`) until it
    is closed; ``None`` for a scheduler started outside an event loop.
    """

    thread: threading.Thread
    loop: asyncio.AbstractEventLoop | None = None


_stopping_host: SchedulerStop | None = None
"""The scheduler host that has begun to stop the runs of this process, if any.

Set by :func:`stop_scheduler_thread` under :data:`_running_lock` before
it looks for the runs to stop, and read under that lock by every launch
(:func:`_host_stopping`): a run is started before the stop looks, which
then ends it, or not at all.  Without it a run started after that one
look was left to outlive its host.  Cleared by the next
:func:`start_scheduler_thread`, a host that stops what it starts.
"""


def _host_stopping() -> bool:
    """Return whether this process's scheduler host is stopping, so that nothing may start.

    The caller holds :data:`_running_lock`.  The stop outlasts
    :func:`stop_scheduler_thread`: a daemon's handlers, and the requests
    they have already passed to its executor, can ask for a run until
    its event loop is closed.  A host with no event loop is its own
    caller's, who goes on once the stop has returned.  Either way the
    process is free again for whoever runs jobs in it next (a test, an
    embedder) without a scheduler of its own.
    """
    host = _stopping_host
    return host is not None and not (host.loop is not None and host.loop.is_closed())


def start_scheduler_thread(
    interval: float = DEFAULT_TICK_INTERVAL_SECONDS,
    endpoint_file: str | None = None,
) -> SchedulerStop:
    """Start the scheduler loop in a daemon thread.

    Called by the kiss-web daemon on startup so scheduled automations
    fire without any external cron process.  Prompt jobs are submitted
    back to the daemon through *endpoint_file*, recorded in
    :data:`_daemon_endpoint_file`.  The daemon calls this on its serve
    loop, which the stop event remembers as the scheduler's host
    (:class:`SchedulerStop`).

    Args:
        interval: Seconds between scheduler passes.
        endpoint_file: The hosting daemon's endpoint file; recorded as
            the module's :data:`_daemon_endpoint_file` so scheduled
            prompt jobs and ``run_now`` tool calls in this process
            target the same daemon.  ``None`` keeps the standard
            endpoint resolution.

    Returns:
        The stop event, to pass to :func:`stop_scheduler_thread`.

    Raises:
        ValueError: When *interval* is no pause the loop can wait
            (:func:`_check_interval`).
    """
    global _daemon_endpoint_file, _stopping_host
    _check_interval(interval)
    if endpoint_file:
        _daemon_endpoint_file = endpoint_file
    stop_event = SchedulerStop()
    with contextlib.suppress(RuntimeError):  # none runs here: not a daemon's scheduler
        stop_event.loop = asyncio.get_running_loop()
    with _running_lock:
        _stopping_host = None  # this host takes over, on the stopped one's loop or not
    stop_event.thread = threading.Thread(
        target=run_scheduler,
        args=(stop_event, interval),
        name="kiss-cron-scheduler",
        daemon=True,
    )
    stop_event.thread.start()
    return stop_event


DEFAULT_JOBS: list[dict[str, str]] = [
    {
        "name": "Recommendations: fifty suggested tasks from your recent work and apps",
        "prompt": "/recommendations now",
        "schedule": "0 */6 * * *",
        "deliver": "none",
    },
    {
        "name": "Good morning: greeting, your recommendations, and what to do today",
        "prompt": "/good_morning now",
        "schedule": "0 8 * * *",
        "deliver": "none",
        "in_chat": "true",
    },
]
"""The jobs every installation gets, by :func:`seed_default_jobs`.

The recommendations job runs the ``/recommendations`` SEA every six
hours (local time); its result is the sidebar's RECOMMENDATIONS
subpanel, not a chat message, so it delivers nowhere.  The morning job
runs ``/good_morning`` at 8:00 local time in a new chat every surface
opens (``in_chat``): a greeting, the recommendations the last 6-hourly
run stored, and the question what to do today, which the user answers
in that chat.
"""


FORMER_DEFAULT_NAMES: dict[str, str] = {
    "Recommendations: five suggested tasks from the last 24 hours": DEFAULT_JOBS[0]["name"],
    "Recommendations: ten suggested tasks from your recent work and apps": DEFAULT_JOBS[0]["name"],
    "Recommendations: twenty suggested tasks from your recent work and apps": (
        DEFAULT_JOBS[0]["name"]
    ),
}
"""Earlier names of the default jobs, by the name they carry now.

A home that seeded a default under its earlier name, or still runs the
job under it, has that default: :func:`seed_default_jobs` never seeds
it again beside the old one or after the user removed it.
"""


def _current_default_name(name: str) -> str:
    """Return the current name of the default job *name* names (itself when not renamed)."""
    return FORMER_DEFAULT_NAMES.get(name, name)


def _seeded_defaults_path() -> Path:
    """The file naming the default jobs this home has already been given."""
    return _cron_dir() / "default-jobs-seeded.json"


def seed_default_jobs() -> list[str]:
    """Install the :data:`DEFAULT_JOBS` this home has never had.

    Called by the kiss-web daemon on startup, so a fresh installation
    (and an existing one on its first start after an update) gets the
    default jobs without any user action.  Each default is seeded once
    per home, recorded in :func:`_seeded_defaults_path`: a job the user
    later removes, pauses or edits is theirs and is never re-created or
    reset, and a job the user already has under a default's name (paused
    or not) stands untouched.  Where a machine serves several users, a
    guest's store is such a home, seeded when it opens with the defaults
    a guest may have (:func:`_guest_refusal`); the others are left out,
    not recorded.  A default renamed by a later version is
    still the same default: its former names
    (:data:`FORMER_DEFAULT_NAMES`) count in the record and in the store.
    The record is read, the jobs are created and the record is written
    under a lock of the seeding's own, so no seeder goes on from a
    record another has since written (it created again a default that
    the other had seeded and the user had removed meanwhile): a seeder
    that finds another at work, a second daemon starting on this home,
    leaves the defaults to it.
    Never raises: a store that cannot be read, parsed, locked or written
    is left as it is and the defaults wait for a later start, as they do
    where the record cannot be written (it is written once before any
    job is created: a default seeded without its record would come back
    after the user removed it).

    Returns:
        The names of the jobs seeded on this call (empty when every
        default was seeded before, another seeder is at work, or the
        store or the record is not writable).
    """
    done: list[str] = []
    try:
        with exclusive_file_lock(
            _seeded_defaults_path().with_suffix(".lock"), blocking=False,
        ) as alone:
            if not alone:
                return done
            try:
                seeded = {
                    _current_default_name(str(n))
                    for n in json.loads(_seeded_defaults_path().read_text("utf-8"))
                }
            except (OSError, ValueError, TypeError):
                seeded = set()
            pending = [
                spec for spec in DEFAULT_JOBS
                if spec["name"] not in seeded and not _guest_refusal(spec)
            ]
            if not pending:
                return done
            # A damaged store is the user's schedules, not an empty one:
            # strict, so nothing is seeded into it.  Whether the user's own
            # job stands under a default's name is decided by ``seed`` under
            # the store lock, so a job created meanwhile is never doubled.
            load_jobs(strict=True)
            # The record first, as it stands: the jobs are rows of the
            # database and the record is a file, so where the file cannot
            # be written nothing is seeded.  A default seeded without its
            # record would be seeded again after the user removed it.
            _cron_dir().mkdir(parents=True, exist_ok=True)
            atomic_write_text(_seeded_defaults_path(), json.dumps(sorted(seeded), indent=2))
            for spec in pending:
                result = _create_or_ensure(
                    "seed",
                    name=spec["name"],
                    prompt=spec.get("prompt", ""),
                    command=spec.get("command", ""),
                    schedule=spec["schedule"],
                    deliver=spec.get("deliver", "none"),
                    model_name="",
                    until_delivered=False,
                    work_dir="",
                    timeout="",
                    in_chat=spec.get("in_chat", "") == "true",
                )
                if "error" in result:
                    logger.warning(
                        "default cron job %r not seeded: %s", spec["name"], result["error"],
                    )
                    continue
                done.append(spec["name"])
            atomic_write_text(
                _seeded_defaults_path(), json.dumps(sorted(seeded | set(done)), indent=2),
            )
    except Exception as exc:  # noqa: BLE001 - startup must not fail on the store
        logger.warning("could not seed the default cron jobs: %s", exc)
    return done


def _daemon_home_marker() -> Path | None:
    """The file naming the home the last kiss-web daemon of this user ran from.

    Brand homes (the stock one and every ``~/.<brand>``) are
    dot-directories of the user's home, so the marker sits beside them
    as ``~/.kiss-web-home``.  A ``KISS_HOME`` anywhere else (tests,
    ad-hoc runs) is nobody's brand home and takes part in no hand-over:
    ``None``.
    """
    home = machine_home()
    if home.parent != Path.home():
        return None
    return home.parent / ".kiss-web-home"


def adopt_previous_home_jobs(now: float | None = None) -> list[str]:
    """Carry the jobs of the home the previous daemon ran from into this one.

    Each brand keeps its own store (the ``cron`` table of the
    ``history.db`` of the stock home and of every ``~/.<brand>`` home,
    or the ``cron/jobs.json`` of a home no release with the table has
    run from yet: :func:`load_jobs` reads both) and only the running
    daemon's store ticks, so a reinstall or deploy that moves the
    daemon to another home (a brand install, an ``rsorcar`` deploy)
    would silently stop every job scheduled in the old one.  Called by
    the kiss-web daemon on startup, before :func:`seed_default_jobs`:
    records this home in :func:`_daemon_home_marker` and, when the
    marker named a different home, copies every job of that home's
    store whose name this store lacks (the user's jobs, paused ones
    included) with a clean failure streak.  A repeating job gets a fresh
    next run; a one-shot keeps its deadline, and a finished job (a
    one-shot that ran, a delivered ``until_delivered`` poll: no next
    run) stays finished, so it is neither resumed nor a duplicate of a
    job created anew.  A job whose schedule cannot be parsed comes over
    disabled, as :func:`tick` would leave it, so it does not cost the
    others their hand-over.  A job already here under the same name, a
    default's former name included, stands as it is.
    Never raises: a store that cannot be read, locked or written is
    left alone and the marker still moves on, so a later start does not
    adopt what the user removed in between.

    Args:
        now: The current time in epoch seconds; ``time.time()`` when ``None``.

    Returns:
        The names of the adopted jobs, in store order.
    """
    marker = _daemon_home_marker()
    if marker is None:
        return []
    home = machine_home()
    adopted: list[str] = []
    try:
        previous = marker.read_text("utf-8").strip() if marker.is_file() else ""
        atomic_write_text(marker, f"{home}\n")
        if not previous or Path(previous) == home:
            return []
        old_jobs = load_jobs(home=Path(previous))
        if not old_jobs:
            return []
        now = time.time() if now is None else now
        with _jobs_lock(blocking=True):
            jobs = load_jobs(strict=True)
            names = {_current_default_name(str(j.get("name"))) for j in jobs}
            for job in old_jobs:
                name = str(job.get("name"))
                if _current_default_name(name) in names:
                    continue
                job = {**job, "failure_streak": 0}
                if job.get("next_run_at") is not None and not job.get("one_shot"):
                    try:
                        job["next_run_at"] = compute_next_run(str(job.get("schedule", "")), now)
                    except (ValueError, OverflowError) as e:
                        _disable_malformed(job, e)
                if any(stored["id"] == job["id"] for stored in jobs):
                    job["id"] = _new_job_id(jobs)
                jobs.append(job)
                names.add(_current_default_name(name))
                adopted.append(name)
            if adopted:
                save_jobs(jobs)
    except Exception as exc:  # noqa: BLE001 - startup must not fail on the store
        logger.warning("could not adopt the cron jobs of the previous home: %s", exc)
        return []
    if adopted:
        logger.info(
            "kiss-cron: adopted %d job(s) from the previous home %s: %s",
            len(adopted), previous, ", ".join(adopted),
        )
    return adopted


def stop_scheduler_thread(stop_event: SchedulerStop) -> None:
    """Stop a scheduler started by :func:`start_scheduler_thread`.

    Sets *stop_event*, waits for the loop to exit — a tick in flight
    finishes launching its due jobs first, with the endpoint still
    recorded — stops the runs this process launched
    (:func:`_stop_runs`) and then forgets the hosting daemon's endpoint
    file (:data:`_daemon_endpoint_file`): once that daemon is down,
    dispatched sub-tasks and ``run_now`` in this process must fall back
    to the standard endpoint resolution instead of a dead endpoint.
    The runs are stopped because the daemon exits next: they are daemon
    threads, and a command job's processes, in a session of their own,
    would run on with no timeout left to end them and no run lock to
    keep the next daemon from starting the job beside them.  A command's
    own process group is ended, not what left it
    (:func:`_kill_command_group`).  They are stopped while the endpoint
    is still recorded, through which a prompt job stops its task.
    Nothing is started from the moment the stop looks for the runs to
    end (:data:`_stopping_host`): a Schedule-panel ``run_now`` and a
    tick that outlasted the wait are refused until the host is gone, a
    daemon with its event loop, any other host when this returns.

    Args:
        stop_event: The event returned by :func:`start_scheduler_thread`.
    """
    global _daemon_endpoint_file, _stopping_host
    stop_event.set()
    stop_event.thread.join(timeout=30)
    with _running_lock:
        _stopping_host = stop_event
    _stop_runs(_HostStopping)
    _daemon_endpoint_file = None
    if stop_event.loop is None:
        with _running_lock:
            _stopping_host = None


def _dump(data: Any) -> str:
    """Return *data* as the YAML text the :func:`cron_job` tool answers with."""
    return str(yaml.safe_dump(data, sort_keys=False))


def _job_view(job: dict[str, Any]) -> dict[str, Any]:
    """Return a compact, human-readable view of a job for listings.

    Args:
        job: The stored job dict.

    Returns:
        A dict with the job's key fields and its times in local time
        (as stored when one cannot be rendered — a malformed job's, a
        next run past the calendar's end — so the listing shows the
        job instead of failing).  The ``timeout`` is a command job's
        only: a prompt job has no time limit.
    """
    view = {
        key: job.get(key)
        for key in (
            "id", "name", "schedule", "deliver", "enabled", "one_shot",
            "until_delivered", "prompt", "command", "last_status",
            "last_delivery",
        )
        if job.get(key) not in (None, "", [])
    }
    if job.get("in_chat"):
        view["in_chat"] = True
    for key in ("work_dir", "model_name"):
        if job.get(key):
            view[key] = job[key]
    if job.get("timeout") and job.get("command"):
        view["timeout"] = job["timeout"]
    for key in ("next_run_at", "last_run_at"):
        if job.get(key):
            try:
                view[key] = format_schedule_time(float(job[key]))
            except (TypeError, ValueError, OverflowError, OSError):
                view[key] = job[key]
    return view


def _enable(job: dict[str, Any]) -> str:
    """Re-enable a paused *job* in place (its next run recomputed when it has none).

    Args:
        job: The stored job record, mutated; the caller saves the store.

    Returns:
        ``""`` on success, else the error text: a one-shot job that has
        already run cannot be resumed, nor a job without a next run
        whose stored schedule gives none (:func:`_next_run_or_error`),
        nor a job its guest may not have (:func:`_guest_refusal`).
    """
    refusal = _guest_refusal(job)
    if refusal:
        return refusal
    if job.get("next_run_at") is None:
        if job.get("one_shot"):
            return f"one-shot job {job['id']!r} already ran; create a new job instead"
        next_run = _next_run_or_error(str(job.get("schedule") or ""))
        if isinstance(next_run, str):
            return next_run
        job["next_run_at"] = next_run
    job["enabled"] = True
    return ""


def _next_run_or_error(schedule: str) -> float | str:
    """Return the next run of *schedule* from now, or the text refusing the schedule.

    Refused: a schedule in no supported form and one with no run left.
    """
    try:
        next_run = compute_next_run(schedule, time.time())
    except ValueError as e:
        return str(e)
    if next_run is None:
        return f"schedule {schedule!r} never fires (in the past?)"
    return next_run


def _update(job: dict[str, Any], name: str, schedule: str, what: str) -> str:
    """Replace *job*'s name, schedule and task (prompt or command) in place.

    A changed schedule recomputes the next run (a one-shot schedule
    makes the job a one-shot); the job keeps its kind: a command job
    gets *what* as its command, a prompt job as its prompt.

    Args:
        job: The stored job record, mutated; the caller saves the store.
        name: The new name.
        schedule: The new schedule (see :func:`compute_next_run`).
        what: The new prompt or shell command.

    Returns:
        ``""`` on success, else the error text (an empty field, an
        unsupported schedule, one that never fires, or what the job's
        guest may not have: :func:`_guest_refusal`).
    """
    name, schedule, what = name.strip(), schedule.strip(), what.strip()
    if not (name and schedule and what):
        return "the name, the schedule and the task must not be empty"
    if schedule != str(job.get("schedule") or ""):
        next_run = _next_run_or_error(schedule)
        if isinstance(next_run, str):
            return next_run
        job["schedule"] = schedule
        job["one_shot"] = is_one_shot(schedule)
        job["next_run_at"] = next_run
    job["name"] = name
    job["command" if job.get("command") else "prompt"] = what
    return _guest_refusal(job)


def _claim_run(
    running: dict[_RunKey, threading.Thread], job_id: _RunKey, me: threading.Thread,
) -> bool:
    """Register *me* as the thread running *job_id* in *running*; ``False`` when one is alive."""
    current = running.get(job_id)
    if current is not None and current.is_alive():
        return False
    running[job_id] = me
    return True


def _release_run(
    running: dict[_RunKey, threading.Thread], job_id: _RunKey, me: threading.Thread,
) -> None:
    """Drop *me*'s registration of *job_id* from *running* (a newer thread's is kept)."""
    if running.get(job_id) is me:
        del running[job_id]


class _RunThread(threading.Thread):
    """A run thread this process launched (:func:`_launch`), its to stop (:func:`_stop_runs`).

    A Stop is raised in the thread only while it executes its job:
    :attr:`stoppable` is set and read under :attr:`stop_lock`, so a
    thread that has ended, whose id may be another thread's by then, is
    never the target.  A Stop that comes before the thread got that far
    is left in :attr:`stop`, for the thread to raise itself.
    """

    def __init__(self, job: dict[str, Any], handoff: dict[str, contextlib.ExitStack]) -> None:
        """Create the thread that runs *job* under the run lock in *handoff*."""
        super().__init__(
            target=_run_locked, args=(job, handoff, self),
            name=f"kiss-cron-job-{job['id']}", daemon=True,
        )
        self.stop_lock = threading.RLock()
        self.stoppable = False
        self.stop: type[KeyboardInterrupt] | None = None

    def begin_run(self) -> None:
        """Under :attr:`stop_lock`: become stoppable, or raise the Stop left for this thread."""
        if self.stop is not None:
            raise self.stop
        self.stoppable = True

    def send_stop(self, stop: type[KeyboardInterrupt]) -> None:
        """Under :attr:`stop_lock`: raise *stop* in the run, once, or leave it for a run to come."""
        if self.stoppable:
            self.stoppable = False
            inject_async_exception(self.ident or 0, stop)
        else:
            self.stop = stop


def _run_locked(
    job: dict[str, Any], handoff: dict[str, contextlib.ExitStack], me: _RunThread,
) -> None:
    """Execute *job* under the run lock taken out of *handoff*, given up when the run is over.

    The lock leaves *handoff* in one step, taken by this thread or
    taken back by its launcher (:func:`_launch`), so it has one owner:
    a thread that finds it gone was started by a launch that then
    failed, and runs nothing.

    Args:
        job: The stored job record to execute.
        handoff: Holds the job's run lock (:func:`_job_run_lock`) as ``"run_lock"``.
        me: The thread this runs on, stoppable while the job executes.
    """
    run_lock = handoff.pop("run_lock", None)
    if run_lock is not None:
        with run_lock:
            try:
                try:
                    locked_call(me.stop_lock, me.begin_run)
                    _execute_job(job)
                finally:
                    # Waits for a stop that is raising its Stop here (this
                    # thread is alive until then), then takes no other.
                    locked_call(me.stop_lock, setattr, me, "stoppable", False)
            except _HostStopping:  # the thread ends here: no traceback in the host's log
                logger.info("Cron job %s stopped: its host is exiting", job["id"])


def _launch(job: dict[str, Any]) -> threading.Thread | None:
    """Start *job*'s run thread, holding the job's run lock and registered in :data:`_running`.

    The caller holds the store lock, under which every run lock is
    taken (:func:`_job_run_lock`), and :data:`_running_lock`: a thread
    only counts as alive once started, so a concurrent
    :func:`running_job_ids` can never observe, and prune, a
    registered-but-idle entry.  The run lock is the thread's once the
    thread has taken it, the first thing it does, and is given up when
    its run is over (:func:`_run_locked`).  A guest's store is held
    with it (:func:`_guest_hold`).

    Args:
        job: The stored job record to execute.

    Returns:
        The started daemon thread, or ``None`` when the job is already
        running, in another process (:func:`_job_run_lock`) or in this
        one (:func:`_claim_run`).
    """
    run_lock = contextlib.ExitStack()
    handoff = {"run_lock": run_lock}
    thread = _RunThread(job, handoff)
    started = False
    try:
        if run_lock.enter_context(_job_run_lock(job["id"])) and _claim_run(
            _running, _run_key(job["id"]), thread,
        ):
            # In one step: a Stop raised meanwhile finds the hold in ``run_lock``.
            call_without_injection(run_lock.enter_context, _guest_hold(thread))
            # ``run_now`` launches on the cron agent's task thread.
            call_without_injection(thread.start)
            started = True
    finally:
        # A thread the process cannot start (its thread limit) must not
        # sit in the registry as a job that looks launched, nor keep the
        # lock of a run that never was.  ``started`` is unset as well
        # when a Stop is raised as ``start()`` returns (Ctrl-C under
        # ``kiss-cron --tick``), with the thread running: the lock is
        # taken back only from a thread that has not taken it, which
        # then runs nothing.
        if not started and handoff.pop("run_lock", None) is not None:
            _release_run(_running, _run_key(job["id"]), thread)
            run_lock.close()
    return thread if started else None


def _launch_or_record(job: dict[str, Any]) -> threading.Thread | None:
    """Launch *job* as :func:`_launch` does, recording a start failure on *job*.

    The caller holds :data:`_running_lock` and the store lock, and
    saves the store when this returns ``None``: a tick has already
    saved the occurrence it consumed (``last_run_at`` set,
    ``next_run_at`` advanced), so the job's ``last_status`` /
    ``last_summary`` are the only record that it never ran.

    Args:
        job: The stored job record to execute.

    Returns:
        The started thread, or ``None`` when it could not start (or the
        job is already running, which the callers exclude).
    """
    try:
        return _launch(job)
    except Exception as e:
        logger.error("Cron job %s could not start: %s", job["id"], e, exc_info=True)
        job["last_status"] = "error"
        job["last_summary"] = f"could not start: {type(e).__name__}: {e}"
        job["last_finished_at"] = time.time()
        job["last_task_id"] = ""
        return None


def start_job(job: dict[str, Any], jobs: list[dict[str, Any]]) -> str:
    """Run *job* now in its own thread (as a tick does), without waiting.

    The caller holds the store lock.  The thread holds the job's run
    lock and is registered in :data:`_running` (:func:`_launch`), so a
    tick in this or another process skips the job while it runs.  A
    second start is refused, as is a start while the job's last run's
    task may still be running (:func:`_claimed_task_id`) or while the
    scheduler's host is stopping (:func:`_host_stopping`), and a thread
    that cannot start is recorded on the job and saved with the rest of
    *jobs* (:func:`_launch_or_record`).

    Args:
        job: The stored job record to execute.
        jobs: The stored jobs, *job* among them.

    Returns:
        ``""`` when the thread started, else the error text (the job is
        already running in this or another process, claimed by its
        task, its host is stopping, or its thread could not start).
    """
    task_id = _claimed_task_id(job, _live_claims())
    if task_id:
        return _claimed_error(job["id"], task_id)
    if job["id"] in running_job_ids() or _running_elsewhere(job["id"]):
        return f"job {job['id']!r} is already running"
    with _running_lock:
        if _host_stopping():
            return f"job {job['id']!r} is not started: the scheduler's host is shutting down"
        thread = _launch_or_record(job)
    if thread is None:
        save_jobs(jobs)
        return str(job["last_summary"])
    return ""


def _claimed_error(job_id: str, task_id: str) -> str:
    """The text refusing a run of *job_id* while its last run's *task_id* may still be running."""
    return (
        f"job {job_id!r} is not run again while its last run's task {task_id} may still be "
        f"running on the daemon; it runs again once that task ends"
    )


def apply_job_action(
    action: str,
    job_id: str,
    name: str = "",
    schedule: str = "",
    what: str = "",
    kind: str = "prompt",
) -> str:
    """Apply one of the Schedule subpanel's buttons to the stored jobs.

    *action* is ``create`` (the header's ``+`` form: a new job named
    *name* with *schedule* running *what* as a prompt or, when *kind*
    is ``command``, as a shell command, with the ``cron_job`` tool's
    defaults for everything else, see :func:`_create_or_ensure`), or
    one applied to the stored job *job_id*: ``remove``, ``pause`` or
    ``resume`` (as the ``cron_job`` tool's actions), ``run_now`` (start
    the job in its own thread and return at once, see :func:`start_job`)
    or ``update`` (replace the name, schedule and task, see
    :func:`_update`).

    Args:
        action: The action name.
        job_id: The id of the job (ignored by ``create``).
        name: The new name (``create`` and ``update``).
        schedule: The new schedule (``create`` and ``update``).
        what: The new prompt or command (``create`` and ``update``).
        kind: ``prompt`` or ``command`` (``create`` only).

    Returns:
        ``""`` on success, else the error text for the user.
    """
    if action == "create":
        if kind not in ("prompt", "command"):
            return f"unknown job kind {kind!r}"
        if not (name.strip() and schedule.strip() and what.strip()):
            return "the name, the schedule and the task must not be empty"
        prompt, command = (what, "") if kind == "prompt" else ("", what)
        result = _create_or_ensure(
            "create", name.strip(), prompt, command, schedule.strip(),
            "local", "", False, "", "",
        )
        return str(result.get("error") or "")
    with _jobs_lock(blocking=True):
        try:
            jobs = load_jobs(strict=True)
        except ValueError as exc:
            return str(exc)
        match = [job for job in jobs if job["id"] == job_id]
        if not match:
            return f"no job with id {job_id!r}"
        job = match[0]
        if action == "run_now":
            return start_job(job, jobs)  # which saves a failed start itself
        if action == "remove":
            jobs = [other for other in jobs if other["id"] != job_id]
        elif action == "pause":
            job["enabled"] = False
        elif action == "resume":
            error = _enable(job)
            if error:
                return error
        elif action == "update":
            error = _update(job, name, schedule, what)
            if error:
                return error
        else:
            return f"unknown action {action!r}"
        save_jobs(jobs)
    return ""


def _find_duplicate(
    jobs: list[dict[str, Any]], candidate: dict[str, Any]
) -> dict[str, Any] | None:
    """Return the stored job that would do the same work as ``candidate``.

    Two jobs are duplicates when they run the same ``prompt`` or
    ``command`` in the same ``work_dir`` on the same ``schedule`` with
    the same ``deliver`` targets (the same prompt scheduled for two
    different projects is two jobs).  The name and model are ignored:
    the user asked for the same thing to be scheduled only once.  Jobs
    that have finished for good (a one-shot that already ran or an
    ``until_delivered`` poll that fired, i.e. ``next_run_at`` is
    ``None``) are not duplicates: recreating them is how a user
    schedules the same thing again.  Paused jobs still count, so the
    caller can suggest resuming instead of adding a copy.

    Args:
        jobs: The stored jobs (already loaded under the store lock).
        candidate: The job about to be created, with stripped fields.

    Returns:
        The matching stored job, or ``None`` when there is none.
    """
    for job in jobs:
        if job.get("next_run_at") is None:
            continue
        if all(
            str(job.get(key) or "").strip() == candidate[key]
            for key in ("prompt", "command", "work_dir", "schedule", "deliver")
        ):
            return job
    return None


def _parse_timeout(text: str) -> float:
    """Parse the optional ``timeout`` of a new command job.

    Args:
        text: The value as passed; empty means ``0`` (the default,
            :data:`COMMAND_TIMEOUT_SECONDS`).

    Returns:
        The seconds, ``0.0`` for an empty *text*.

    Raises:
        ValueError: With the message for the user when *text* is not a
            finite number of at least ``0``.
    """
    try:
        number = float(text) if text.strip() else 0.0
    except ValueError:
        raise ValueError(f"timeout {text!r} is not a number") from None
    if not (number >= 0 and math.isfinite(number)):
        raise ValueError(f"timeout {text!r} must be a finite number of at least 0")
    return number


def _create_or_ensure(
    action: str,
    name: str,
    prompt: str,
    command: str,
    schedule: str,
    deliver: str,
    model_name: str,
    until_delivered: bool,
    work_dir: str,
    timeout: str,
    in_chat: bool = False,
) -> dict[str, Any]:
    """Register a job (the ``create`` and ``ensure`` actions of :func:`cron_job`).

    The arguments are those of :func:`cron_job`, which documents them
    and the two actions.  Shared with the Schedule subpanel's ``+``
    form (:func:`apply_job_action` ``create``), which needs the result
    as data rather than YAML, and with :func:`seed_default_jobs`, whose
    private ``seed`` action is a ``create`` that leaves a job already
    stored under the default's name (or a former one, see
    :func:`_current_default_name`) as it is, paused or not: the check
    runs under the store lock, so a job created meanwhile counts.

    Returns:
        ``{"created": <job view>}`` (with a ``note`` when the delivery
        was forced to ``none``), ``{"exists": ...}`` / ``{"resumed": ...}``
        for ``ensure`` (``exists`` also for ``seed``), or ``{"error":
        <text>}`` (a duplicate also carries the ``existing`` job).
    """
    if not name or not schedule:
        return {"error": f"{action} requires name and schedule"}
    if bool(prompt.strip()) == bool(command.strip()):
        return {"error": f"{action} requires exactly one of prompt or command"}
    note = ""
    if _gateway_delivery(command, deliver) != deliver:
        note = (
            "a gateway tick never posts into a chat: delivery set to none "
            "(ticks that served messages or failed are logged in "
            f"{_output_dir()}/<job_id>.md)"
        )
        deliver = "none"
    next_run = _next_run_or_error(schedule)
    if isinstance(next_run, str):
        return {"error": next_run}
    try:
        timeout_seconds = _parse_timeout(timeout)
    except ValueError as e:
        return {"error": str(e)}
    if timeout_seconds and prompt.strip():
        return {"error": "timeout is a command job's: a prompt job has no time limit"}
    run_dir = ""
    if work_dir.strip():
        try:
            run_dir = str(Path(work_dir.strip()).expanduser().resolve())
            # A guest names a folder a guest may work in, and learns of no other.
            is_dir = guest.work_dir(run_dir) == run_dir and Path(run_dir).is_dir()
        except (OSError, RuntimeError, ValueError):
            # No such user's home, a NUL in the name, a name too long.
            is_dir = False
        if not is_dir:
            return {"error": f"work_dir {work_dir!r} is not a directory"}
    created_at = time.time()
    job = {
        "id": "",  # given under the store lock, where no stored job has it
        "name": name,
        "prompt": prompt.strip(),
        "command": command.strip(),
        "schedule": schedule.strip(),
        "deliver": deliver.strip() or "local",
        "model_name": model_name.strip(),
        "work_dir": run_dir,
        "timeout": timeout_seconds,
        "enabled": True,
        "one_shot": is_one_shot(schedule),
        "until_delivered": bool(until_delivered),
        "in_chat": bool(in_chat),
        "created_at": created_at,
        # The window the first run covers starts at creation and keeps
        # growing until a run succeeds (see run_context).
        "covered_until": created_at,
        "next_run_at": next_run,
        "last_run_at": None,
        "last_status": "",
        "last_summary": "",
        "last_delivery": [],
    }
    with _jobs_lock(blocking=True):
        try:
            jobs = load_jobs(strict=True)
        except ValueError as exc:
            return {"error": str(exc)}
        duplicate = _find_duplicate(jobs, job)
        if action == "seed":
            for row in jobs:
                if _current_default_name(str(row.get("name"))) == name:
                    return {"exists": _job_view(row)}
        if action == "ensure":
            named = [j for j in jobs if j.get("name") == name]
            existing = named[0] if named else duplicate
            if existing is not None:
                if existing.get("enabled"):
                    return {"exists": _job_view(existing)}
                error = _enable(existing)
                if error:
                    return {"error": error}
                save_jobs(jobs)
                return {"resumed": _job_view(existing)}
        if duplicate is not None:
            state = "paused" if not duplicate.get("enabled") else "scheduled"
            hint = (
                f"resume it with cron_job('resume', job_id={duplicate['id']!r})"
                if state == "paused"
                else "remove it first if you want to replace it"
            )
            return {
                "error": f"duplicate: job {duplicate['id']!r} "
                f"({duplicate.get('name')!r}) is already {state} with the "
                f"same {'command' if job['command'] else 'prompt'}, schedule "
                f"and delivery targets; {hint}",
                "existing": _job_view(duplicate),
            }
        refusal = _guest_refusal(job, len(jobs))
        if refusal:
            return {"error": refusal}
        job["id"] = _new_job_id(jobs)
        jobs.append(job)
        save_jobs(jobs)
    result: dict[str, Any] = {"created": _job_view(job)}
    if note:
        result["note"] = note
    return result


def cron_job(
    action: str,
    job_id: str = "",
    name: str = "",
    prompt: str = "",
    command: str = "",
    schedule: str = "",
    deliver: str = "local",
    model_name: str = "",
    until_delivered: bool = False,
    work_dir: str = "",
    timeout: str = "",
    in_chat: bool = False,
) -> str:
    """Manage scheduled automations (cron jobs) stored in the local history database.

    Translate the user's natural-language request (e.g. "every weekday
    at 9am", "in 30 minutes", "every 2 hours") into one of the four
    supported schedule forms yourself before calling this tool.

    Actions:

    - ``create``: register a job.  Requires ``name``, ``schedule``,
      and exactly one of ``prompt`` (an LLM task run unattended in a
      fresh session) or ``command`` (a shell command run without any
      LLM; its stdout is delivered verbatim).  Refused with an
      ``error`` (and the ``existing`` job) when a job with the same
      prompt/command, schedule and delivery targets is already
      scheduled or paused — do not retry under another name; tell the
      user it exists, or ``remove``/``resume`` the existing job.
    - ``ensure``: ``create`` unless a job with the same ``name`` (or,
      failing that, a ``create``-duplicate of the spec) already exists:
      an enabled one is left as it is (``exists``), a paused one is
      resumed (``resumed``); only when there is none is the job created.
      Atomic under the store lock, for a job that code re-registers on
      every trigger.
    - ``list``: list all jobs with their next/last run times.
    - ``remove`` / ``pause`` / ``resume``: manage the job named by
      ``job_id``.
    - ``run_now``: execute the job named by ``job_id`` immediately and
      deliver its result (the regular schedule is unaffected); refused
      while a run of that job is in progress.

    Prefer ``command`` jobs for polls and checks ("is X released yet?",
    "did the build finish?", "is the site up?"): a shell command such as
    ``if curl -s URL | grep -q 'X'; then echo 'X is out'; fi`` costs
    nothing per run, prints only when there is news and exits 0 (so a
    quiet poll is silent, not an error), while a ``prompt`` job starts a
    full LLM session every time.  A poll that should stop once it has
    fired ("tell me WHEN X happens") gets ``until_delivered=True``: the
    job disables itself after its first successfully delivered
    non-silent result (also when triggered by ``run_now``) instead of
    repeating the same news on every tick.  An always-on gateway for a
    messaging channel is likewise best a ``command`` job: build the
    command with the ``gateway_command`` tool first, then schedule it
    here (typically ``"every 2m"``); as a ``prompt`` job it would start
    an LLM session on every tick.  A gateway command is always stored
    with ``deliver`` ``none`` so its ticks never post status into the
    chat.  A ``prompt`` that is a slash command with text
    (``/recommendations now``) runs that SEA directly on every tick, as
    the chat does.

    Jobs due at the same time run concurrently, each in its own scratch
    directory that is removed when the run ends; a job whose previous
    run is still in progress is not started again until it finishes.
    A job that must work inside a specific project ("run the tests in
    /home/me/proj every night and fix them") names that directory as
    ``work_dir``; in a git repository the run isolates its edits in a
    worktree and merges them back with its own ``create_worktree`` /
    ``commit_and_merge`` tools, exactly like a chat task.  A prompt job
    runs until it finishes, on the default budget of Settings (a
    ``/command`` prompt on the budget that command sets for itself); a
    command is stopped once it exceeds its ``timeout`` (600 s unless
    the job names another).

    Schedule forms (a time is read in the local time of this machine:
    do not convert it to UTC):

    - Repeating interval: ``"every 30m"``, ``"every 2h"``
      (units ``s``, ``m``, ``h``, ``d``).
    - Repeating cron: standard 5-field expression, e.g. ``"0 9 * * 1-5"``
      for 9:00 on weekdays.
    - One-shot delay: ``"30m"``, ``"1d"`` (runs once, that far from now).
    - One-shot timestamp: ISO 8601, e.g. ``"2026-01-15T14:00"`` (local
      time unless it carries an offset).

    Delivery (``deliver``): comma-separated targets.  ``local`` (default)
    only appends to ``$KISS_HOME/cron/output/<job_id>.md``; any other
    target is ``<channel>[:<chat>]`` using an authenticated channel
    agent, e.g. ``telegram:123456``, ``slack:general``, ``ntfy``,
    ``discord:987``, ``email:user@example.com``.  A job whose result is
    exactly ``[SILENT]`` (or a command with empty output) delivers
    nothing.

    The kiss-web daemon runs the scheduler automatically; jobs fire
    while the daemon is up.  ``kiss-cron --daemon`` / ``--tick`` also
    run the scheduler standalone, where command jobs work on their own
    but prompt jobs still need a reachable kiss-web daemon.

    Args:
        action: One of ``create``, ``ensure``, ``list``, ``remove``,
            ``pause``, ``resume``, ``run_now``.
        job_id: Job identifier (required for remove/pause/resume/run_now).
        name: Short human-readable job name (create; the identity an
            ``ensure`` looks up).
        prompt: The LLM task to run on schedule (create).
        command: Shell command to run instead of an LLM task (create).
        schedule: Schedule string in one of the four forms above (create).
        deliver: Comma-separated delivery targets (create; default
            ``local``).
        model_name: LLM model of a prompt job, only when the user names
            one for it (create; empty, the usual case, runs the job on
            the default model of Settings, or on the model a
            ``/command`` prompt's SEA sets for itself).
        until_delivered: Disable the job after its first non-silent
            delivery (create; for "notify me when ..." polls).
        work_dir: Existing directory the run works in — the command's
            working directory or the prompt session's work directory
            (create; empty uses a private scratch directory).
        timeout: Seconds a command job may run, as a string like
            ``"1800"`` (create; empty or ``"0"`` is 600).  A value
            above zero is refused for a prompt job, which has no time
            limit.
        in_chat: Run the prompt as a message typed in a new chat
            instead of unattended (create; a greeting or a question the
            user answers in that chat, e.g. the morning
            ``/good_morning`` job): submitted verbatim (a ``/command
            text`` runs that SEA), without the unattended preamble,
            under its own chat tab every surface opens.

    Returns:
        A YAML string describing the result (created job, job list,
        confirmation, or an ``error`` key explaining what went wrong).
        A guest of the machine (:mod:`kiss.core.guest`) manages a
        schedule of their own, kept in the guest's store: its jobs run
        as that guest, and what a guest may not schedule is refused
        (:func:`_guest_refusal`).
    """
    if action in ("create", "ensure"):
        return _dump(_create_or_ensure(
            action, name, prompt, command, schedule, deliver, model_name,
            until_delivered, work_dir, timeout, in_chat,
        ))

    if action == "list":
        return _dump({"jobs": [_job_view(job) for job in load_jobs()]})

    if action in ("remove", "pause", "resume"):
        if not job_id:
            return _dump({"error": f"{action} requires job_id"})
        error = apply_job_action(action, job_id)
        return _dump({"error": error} if error else {action: job_id})

    if action == "run_now":
        # The job is loaded and registered like a tick's run thread in
        # the CANONICAL module's registry (a dispatched cron session
        # runs a synthetic copy of this module, see
        # ``_daemon_endpoint_file``), under the store lock the tick
        # holds from its running-jobs snapshot through its launches: an
        # edit or removal committed before the lock is taken is what
        # runs (or refuses), a tick skips the job meanwhile and a second
        # run_now is refused.  Like that thread, this one holds the
        # job's run lock until the run's outcome is recorded, for the
        # schedulers of other processes (:func:`_job_run_lock`).
        canonical = importlib.import_module("kiss.agents.sorcar.cron_agent")
        me = threading.current_thread()
        # The registration sits inside the ``try`` so a stop injected
        # between the store and the run still unregisters this thread
        # (a stale entry would refuse every later run_now while the
        # thread lives on in its dispatcher).
        # ``_running_lock`` is taken through ``locked_call``: this runs
        # on the cron agent's task thread, where the stop injection
        # would leak a plain ``with`` (CPython gh-74174).
        try:
            with contextlib.ExitStack() as run_lock:
                with _jobs_lock(blocking=True):
                    jobs = load_jobs()
                    match = [job for job in jobs if job["id"] == job_id]
                    task_id = _claimed_task_id(match[0], _live_claims()) if match else ""
                    claimed = bool(match) and not task_id and (
                        run_lock.enter_context(_job_run_lock(job_id))
                        and locked_call(
                            canonical._running_lock, _claim_run, canonical._running,
                            _run_key(job_id), me,
                        )
                    )
                if not match:
                    return _dump({"error": f"no job with id {job_id!r}"})
                if task_id:
                    return _dump({"error": _claimed_error(job_id, task_id)})
                if not claimed:
                    return _dump({"error": f"job {job_id!r} is already running"})
                _execute_job(match[0])
        finally:
            locked_call(
                canonical._running_lock, _release_run, canonical._running, _run_key(job_id), me,
            )
        refreshed = [job for job in load_jobs() if job["id"] == job_id]
        return _dump({"ran": _job_view(refreshed[0] if refreshed else match[0])})

    return _dump({
        "error": f"unknown action {action!r}: use create, ensure, list, remove, "
        "pause, resume, or run_now"
    })


@functools.cache
def _channel_cli_name(channel: str) -> str:
    """Return the console-script name of a channel agent's CLI.

    Looks the channel's ``main`` up among the installed
    ``console_scripts`` entry points (``kiss-telegram`` for
    ``telegram``, but ``kiss-gchat`` for ``googlechat`` and ``kiss-ha``
    for ``homeassistant``), falling back to ``kiss-<channel>`` when
    the package is not installed as a distribution.  Looked up once per
    process: :func:`gateway_target` asks for every channel's name on
    each Connectors reply, and a scan of the entry points takes
    milliseconds.

    Args:
        channel: The channel's module short name (``"telegram"``).

    Returns:
        The CLI command name.
    """
    target = f"kiss.agents.third_party_agents.{channel}.{channel}_sea:main"
    for entry in entry_points(group="console_scripts"):
        if entry.value == target:
            return entry.name
    return f"kiss-{channel}"


_VARIABLE = r"\$\w+(?!\w)|\$\{\w+\}"
_WORD_END = r"(?=[ \t\n;|&()]|[<>](?!\()|\Z)"
_SHELL_WORD = (
    r"(?!#|(?:\d+|\{\w+\})[<>])(?:"
    r"""[^\s'"\\`$;|&<>()]"""
    rf"|{_VARIABLE}"
    r"|\\[^\n]"
    r"|'[^']*'"
    rf'|"(?:[^"\\`$]|{_VARIABLE}|\\[^\n`$])*"'
    rf")+{_WORD_END}"
)
"""A word of a bash command that the gateway reader understands.

Literal characters, plain variable references (``$HOME``, ``${HOME}``),
backslash escapes and quoted strings that hold no substitution, up to a
blank, a newline, a shell operator or the end (:data:`_WORD_END`: a
``<(`` or ``>(`` continues the word with a process substitution).  It
begins no comment and is not the descriptor of a redirection (``2>``,
``{fd}>``).  Bash and ``shlex`` read such text alike: the same words,
and the same text once their quotes are removed.  Anything else
(``$(...)``, backquotes, ``${X:-...}``, ``$'...'``, an escaped ``$`` or
backquote inside double quotes, a line continuation, other white
space) is not read, so no word is cut where bash would not cut it.
"""

_SHELL_WORDS = re.compile(rf"[ \t]*{_SHELL_WORD}(?:[ \t]+{_SHELL_WORD})*")
"""The words (:data:`_SHELL_WORD`) a simple command begins with."""

_ASSIGNMENT = r"[A-Za-z_]\w*(?:\[|\+?=)"
_RESERVED = (
    r"(?:!|\{|\}|\[\[|\]\]|case|coproc|do|done|elif|else|esac|fi|for|function|if|in|select|then"
    rf"|time|until|while){_WORD_END}"
)
_COMMAND_WORD = rf"(?!{_RESERVED}|{_ASSIGNMENT}){_SHELL_WORD}"
_REDIRECTION = rf"[ \t]*\d*(?:<<<|>>|>\||<>|[<>])[ \t]*{_SHELL_WORD}"
_LOOKUP = re.compile(
    rf'("?)\$\([ \t]*({_COMMAND_WORD}(?:[ \t]+{_SHELL_WORD})*)(?:{_REDIRECTION})*'
    rf"(?:[ \t]*\|[ \t]*{_COMMAND_WORD}(?:[ \t]+{_SHELL_WORD}|{_REDIRECTION})*)*"
    rf"[ \t]*\)\1{_WORD_END}"
)
"""A program looked up by a command: ``$(...)`` or ``"$(...)"`` as a whole word.

Group 1 is the quote of a quoted lookup.  The substitution holds one
pipeline of simple commands on one line: the finder with its arguments
(group 2, :data:`_SHELL_WORD` words), then its redirections, then the
commands it is piped through (``|``, not ``||``), each a word followed
by words and redirections.  A redirection is an operator that takes a
word (``2>``, ``>>``, ``<``, ``<<<``, ``<>``, ``>|``) and that word.
No argument of the finder follows a redirection, so group 2 holds all
its arguments.  No command is a bash reserved word (``if``, ``{``,
``case``, whose patterns end with a ``)``) or begins like a variable
assignment (``A=1``; ``a[``, whose subscript bash reads up to its
``]``, blanks and parentheses included): bash parses such text as
this pattern does, and ends the substitution at the same ``)``.
"""

_LAUNCHER = re.compile(rf"(?!{_ASSIGNMENT})(?:.*/)?(kiss-[a-z0-9]+)(?:\.exe)?", re.DOTALL)
"""A program path whose last component is a ``kiss-<name>`` launcher (group 1).

``.exe`` is its suffix on Windows.  A word that begins like a variable
assignment, a name followed by ``=``, ``+=`` or ``[``, is no program
(``TOOL=/opt/kiss-slack``; ``a[1?1:2/kiss-slack ]=x``, whose subscript
bash reads up to its ``]``, the blank included); an ``=`` further on
(``/opt/a=b/kiss-slack``) is part of the path.
"""


def _command_words(text: str) -> list[str]:
    """Return the words of the simple command that *text* begins with.

    The reading stops at the first shell operator, newline, comment or
    text that is no :data:`_SHELL_WORD`.

    Args:
        text: A shell command, or the rest of one.

    Returns:
        The words, quotes removed; ``[]`` when *text* begins with none.
    """
    words = _SHELL_WORDS.match(text)
    return shlex.split(words.group()) if words else []


def _gateway_tick(command: str) -> tuple[str, str] | None:
    """Return the launcher and the chat of a channel CLI's gateway tick.

    *command* is one when the simple command bash starts it with runs a
    ``kiss-<name>`` launcher with a ``--channel`` argument, i.e. what
    :func:`gateway_command` builds, with or without other arguments.
    Nothing is expanded or run, and only the words that bash and this
    reader split alike are read (:func:`_command_words`):

    - The first word is the program.  It names the launcher when it is
      a path to it (:data:`_LAUNCHER`: ``kiss-slack``,
      ``"/my tools/kiss-slack.exe"``), or a lookup (:data:`_LOOKUP`:
      ``"$(command -v kiss-slack)"``, ``$(ls -d ~/ext/*/kiss-slack |
      tail -n1)``) whose finder is given, options aside, one or more
      such paths, all to the same launcher.  What a lookup prints is
      not known without running it: its finder is trusted to print
      paths it was given, or nothing.  Bash splits what an unquoted
      lookup prints at white space and, when it prints nothing, takes
      the next word for the program: there, each part of a path with
      a blank and the next word, unless it is an option, must be such
      a path too.
    - A later word is ``--channel`` or ``--channel=<chat>``.

    So a program whose name or folder only begins like a launcher's
    (``kiss-slack-export``, ``"/opt/kiss-slack archive/bin/backup"``),
    a launcher mentioned as data (``printf 'kiss-slack --channel=X'``)
    and the ``--channel`` of another command (``kiss-slack --version;
    backup --channel=X``) make no gateway tick: the Connectors subpanel
    removes the jobs this function finds.

    Args:
        command: The shell command of a job (empty for a prompt job).

    Returns:
        ``(launcher, chat)``, e.g. ``("kiss-slack", "#eng")``, the chat
        being the value of the first ``--channel`` word (``""`` when no
        word follows a bare ``--channel``), or ``None`` when *command*
        is no gateway tick.
    """
    command = command.lstrip(" \t\n")
    lookup = _LOOKUP.match(command)
    if lookup:
        finder = shlex.split(lookup.group(2))
        arguments = _command_words(command[lookup.end():])
        named = finder[1:]
        if not lookup.group(1):
            named = [*" ".join(named).split(), *arguments[:1]]
        named = [word for word in named if not word.startswith("-")]
    else:
        words = _command_words(command)
        named, arguments = words[:1], words[1:]
    names = [_LAUNCHER.fullmatch(word) for word in named]
    launchers = {name.group(1) for name in names if name}
    if len(launchers) != 1 or not all(names):
        return None
    launcher = launchers.pop()
    for index, word in enumerate(arguments):
        if word.startswith("--channel="):
            return launcher, word.removeprefix("--channel=")
        if word == "--channel":
            return launcher, arguments[index + 1] if index + 1 < len(arguments) else ""
    return None


def _is_gateway_command(command: str) -> bool:
    """Return whether *command* is a channel CLI's gateway tick (see :func:`_gateway_tick`).

    Args:
        command: The shell command of a job to create (empty for a
            prompt job).

    Returns:
        ``True`` for a gateway tick command.
    """
    return _gateway_tick(command) is not None


def gateway_target(command: str) -> tuple[str, str] | None:
    """Return the channel and the chat that the gateway tick *command* serves.

    The inverse of :func:`gateway_command`, for the stored jobs: the
    Connectors subpanel marks a connector whose gateway is scheduled.

    Args:
        command: The shell command of a job (empty for a prompt job).

    Returns:
        ``(channel, chat)``, e.g. ``("googlechat", "spaces/AAA")`` for a
        ``kiss-gchat --channel=spaces/AAA`` tick, or ``None`` when
        *command* is no gateway tick of an installed channel.
    """
    from kiss.agents.sorcar.agent_dispatch import available_channels

    tick = _gateway_tick(command)
    if tick is None:
        return None
    launcher, chat = tick
    for channel in available_channels():
        if _channel_cli_name(channel) == launcher:
            return channel, chat
    return None


def _gateway_delivery(command: str, deliver: str) -> str:
    """Return the delivery spec a job may keep given its command.

    A gateway tick never posts into a chat: when *command* is a gateway
    tick (:func:`_is_gateway_command`) and *deliver* names a channel
    target, the result is ``"none"``; otherwise *deliver* is returned
    unchanged.  Applied when a job is created and when the store is
    loaded, so gateway jobs stored before this rule existed are
    normalised the same way.

    Args:
        command: The job's shell command (empty for a prompt job).
        deliver: The requested comma-separated delivery targets.

    Returns:
        The delivery spec to store.
    """
    if _is_gateway_command(command) and _has_channel_target(deliver):
        return "none"
    return deliver


def _has_channel_target(deliver: str) -> bool:
    """Return whether a ``deliver`` spec names any messaging-channel target.

    Args:
        deliver: Comma-separated delivery targets as passed to
            :func:`cron_job`.

    Returns:
        ``True`` when at least one target is neither ``local`` nor
        ``none`` (nor empty).
    """
    return any(
        target.strip() not in ("", "local", "none") for target in deliver.split(",")
    )


def gateway_command(
    channel: str, chat: str, pairing: bool = True, workspace: str = "",
    allow_users: str = "",
) -> str:
    """Build the shell command for one always-on gateway tick of a messaging channel.

    An always-on gateway makes a chat on a messaging channel a prompt
    surface for Sorcar: every tick fetches the chat's pending messages,
    runs a task per message, and replies in-channel.  Set one up by
    calling this tool FIRST, then scheduling its result as a
    ``command`` job with ``cron_job("create", command=<result>,
    schedule="every 2m", ...)`` — never as a ``prompt`` job, which
    would start a paid LLM session on every tick even when nobody
    wrote anything.  The command runs the CLI tick with ``--quiet``
    (replies go to the channel itself), so a tick that finds nothing
    prints nothing and is silent; one that served messages or failed
    is logged locally only — ``cron_job`` stores a gateway job with
    ``deliver`` ``none`` whatever was requested, so no tick ever posts
    status chatter into the chat it serves.  Who is served: with
    *allow_users* and no *pairing*, those senders only (everyone else
    is ignored); with *pairing*, those senders plus the ones the owner
    approved, while anyone else gets the approval code; with neither,
    everyone who can write in the chat.

    Args:
        channel: Channel name, e.g. "telegram", "slack", "Google Chat" (case/spaces ignored).
        chat: Chat id; a chat/room NAME works only on Slack, Discord, Matrix and Google Chat.
        pairing: Whether unknown senders get a one-time approval code instead of service.
        workspace: Account identifier for multi-account channels; empty = default account.
        allow_users: Comma-separated sender ids or usernames to serve; empty = no allow list.

    Returns:
        The command line to schedule (e.g.
        ``kiss-telegram --channel=-100123 --pairing --quiet``), or a
        string starting with ``error:`` when *channel* is unknown or
        has no gateway mode.
    """
    from kiss.agents.sorcar.agent_dispatch import available_channels, find_squashed

    matched = find_squashed(channel, available_channels())
    if matched is None:
        return f"error: unknown channel {channel!r}"
    channel = matched
    module = importlib.import_module(
        f"kiss.agents.third_party_agents.{channel}.{channel}_sea"
    )
    if not callable(getattr(module, "_make_backend", None)):
        return f"error: channel {channel!r} has no gateway (poll) mode"
    if not chat.strip():
        return "error: chat is required (a chat id or channel name)"
    parts = [_channel_cli_name(channel), f"--channel={shlex.quote(chat.strip())}"]
    if allow_users.strip():
        parts.append(f"--allow-users={shlex.quote(allow_users.strip())}")
    if pairing:
        parts.append("--pairing")
    if workspace.strip():
        parts.append(f"--workspace={shlex.quote(workspace.strip())}")
    parts.append("--quiet")
    return " ".join(parts)


CRON_DISPATCH_PREAMBLE = (
    "You are the cron scheduling agent: this session already has the "
    "cron_job tool for managing scheduled automations — use it directly "
    "and immediately, without exploring any source code.  Translate the "
    "user's natural-language schedule into one of the tool's four "
    "supported schedule forms yourself.  All schedule times are the local "
    "time of this machine: write \"9am\" as hour 9 and convert times the "
    "user gives in another zone to this machine's local time (do not "
    "assume UTC).  Pass "
    "model_name only when the user names a model for the job: a job "
    "without one runs on the default model of Settings (a /command "
    "prompt on the model that command sets for itself, if any).  For polls and "
    "checks (\"is X "
    "released?\", \"is the site up?\") create a no-LLM command job (curl/"
    "grep pipeline that prints only when there is news) rather than a "
    "prompt job, and pass until_delivered=True when the user wants to be "
    "told once.  For an always-on gateway on a messaging channel (\"make "
    "my Telegram group a chat surface\", \"run a gateway tick on Slack "
    "channel eng every 2 minutes\") FIRST call gateway_command(channel, "
    "chat, pairing) to convert the request into the channel CLI's tick "
    "command, THEN schedule that exact string as a command job (default "
    "schedule \"every 2m\", deliver \"none\"); a gateway scheduled as a "
    "prompt job burns tokens on every tick, so schedule one that way only "
    "when the user explicitly asks for a prompt job.  A job that "
    "must work inside a specific project (\"run the tests in "
    "/home/me/proj nightly and fix them\") gets that directory as "
    "work_dir (in a git repository the run commits and merges its own "
    "changes with its create_worktree / commit_and_merge tools).  A "
    "prompt job has no time limit and no budget of its own (every run "
    "gets the default budget of Settings, a /command prompt the budget "
    "that command sets for itself, if any); timeout is for command jobs "
    "(seconds; default 600).  create "
    "refuses a job whose prompt/command, schedule and delivery match an "
    "existing scheduled or paused job: report that to the user instead "
    "of retrying under a different name.  Never call run_agent here: it "
    "would just recurse into another session like this one.  Act only "
    "through cron_job and gateway_command: never edit source files, run "
    "test suites or debug the channel CLI — when the scheduled command "
    "itself is broken, report the failing command and its output in your "
    "result so it is fixed in a normal development task.\n\n"
)
"""Guidance appended to the system prompt of every cron-management session.

Appended by the SEA's ``system_prompt`` method, which the daemon applies when
``run_agent`` is called with ``"cron"`` as the agent (after the
``channel`` kind's generic preamble).
"""


class CronAgentSea(ChannelSea):
    """The ``/cron_agent`` SEA."""

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the cron tools (``kiss.server.sorcar.run`` SEA contract).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``.

        Returns:
            The :func:`cron_job` and :func:`gateway_command` tools; for
            a guest of the machine :func:`cron_job` alone: a gateway is
            the owner's to schedule.
        """
        return tools + ([cron_job] if guest.active() else [cron_job, gateway_command])

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/cron help``."""
        return (
            "Scheduled automations: create, list, pause, resume, remove or run now "
            "the cron jobs of this KISS home (a polled messaging gateway is a cron "
            "job too)."
        )

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Configure a cron-management session: a channel in the cron work directory.

        A ``ChannelSea``: no git lifecycle (managing the job store needs
        none), nothing inherited from the calling task, the channel
        preamble in the system prompt.  Classification is off: unattended
        scheduled automations should not spend a classifier round trip.
        A guest's session works where a guest's task does, in the work
        folder of the guest's home: the cron work directory and a
        channel's scratch directory would be folders of the guest's
        store, which no program of the guest writes.
        """
        return settings | {"work_dir": guest.work_dir("") if guest.active() else cron_work_dir()}

    def system_prompt(self, system_prompt: str) -> str:
        """Return :data:`CRON_DISPATCH_PREAMBLE`, appended to the session's system prompt."""
        return system_prompt + "\n\n" + CRON_DISPATCH_PREAMBLE


def cron_work_dir() -> str:
    """Return the work directory of cron-management sessions.

    A ``run_agent(agent="cron", ...)`` session manages the job store
    of this KISS home and never touches the calling project, so it
    runs in ``$KISS_HOME/cron/work``.  Scheduled runs do not share it:
    each gets a private directory under ``$KISS_HOME/cron/runs`` (see
    :func:`_execute_job`).

    Returns:
        The cron work directory path (created when absent).
    """
    work_dir = _cron_dir() / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    return str(work_dir)


#: How long an interrupted ``kiss-cron`` or a stopping scheduler host
#: waits for the runs it stopped (:func:`_stop_runs`) before it exits
#: anyway; a killed command is reaped within five seconds
#: (:func:`_reap_killed_command`), a prompt job's task stopped or given
#: up within thirty (``agent_dispatch.kill_agent_job``), its claim then
#: recorded.
_STOP_RUNS_GRACE_SECONDS = 40.0


def _stop_runs(stop: type[KeyboardInterrupt] = KeyboardInterrupt) -> None:
    """Stop every run this process launched and wait, bounded, for the runs to end.

    For ``kiss-cron --tick`` / ``--daemon`` ended by Ctrl-C and for the
    kiss-web daemon stopping its scheduler
    (:func:`stop_scheduler_thread`): the runs are daemon threads, which
    the exiting process would abandon, and with them a command job's
    process tree (in its own process group, out of the terminal's
    SIGINT) to run on unattended, past the timeout its run enforced.
    Each run gets the daemon's Stop, a
    ``KeyboardInterrupt`` raised in its thread, on which a command's
    tree is killed and reaped (:func:`_run_command_job`) and a prompt
    job's task stopped, the stop awaited (:func:`_run_prompt_job`).
    A ``run_now`` runs on its caller's thread, under the daemon the cron
    agent's task, and is that caller's to stop: the daemon stops its
    tasks itself, and a second Stop raised in one would cut short the
    cleanup the first one started.

    Args:
        stop: The Stop to raise: :class:`_HostStopping` from a host
            that leaves alone what left a command's process group.
    """
    with _running_lock:
        threads = [
            thread for thread in _running.values()
            if isinstance(thread, _RunThread) and thread.is_alive()
        ]
    for thread in threads:
        locked_call(thread.stop_lock, thread.send_stop, stop)
    deadline = time.monotonic() + _STOP_RUNS_GRACE_SECONDS
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))


def _tick_interval(text: str) -> float:
    """Parse ``--interval`` (:func:`_check_interval`)."""
    try:
        seconds = float(text)
        _check_interval(seconds)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r}: {exc}") from None
    return seconds


def main() -> None:
    """Run the ``kiss-cron`` CLI: manage jobs or run the scheduler."""
    parser = argparse.ArgumentParser(prog="kiss-cron")
    parser.add_argument("--daemon", action="store_true", help="Run the scheduler loop")
    parser.add_argument(
        "--interval",
        type=_tick_interval,
        default=DEFAULT_TICK_INTERVAL_SECONDS,
        help="Seconds between scheduler passes in --daemon mode",
    )
    parser.add_argument("--tick", action="store_true", help="Run one scheduler pass")
    parser.add_argument("--list", action="store_true", help="List all jobs")
    parser.add_argument("--create", default="", metavar="NAME", help="Create a job")
    parser.add_argument("--schedule", default="", help="Schedule for --create")
    parser.add_argument("--prompt", default="", help="LLM task for --create")
    parser.add_argument("--command", default="", help="Shell command for --create")
    parser.add_argument("--deliver", default="local", help="Delivery targets")
    parser.add_argument(
        "-m", "--model", default="",
        help="Model of a prompt job (default: the default model of Settings)",
    )
    parser.add_argument(
        "--until-delivered", action="store_true",
        help="Disable the job after its first non-silent delivery",
    )
    parser.add_argument(
        "--work-dir", default="", metavar="DIR",
        help="Directory the run works in (default: a private scratch directory)",
    )
    parser.add_argument(
        "--timeout", default="", metavar="SECONDS",
        help="Seconds a --command job may run (default 600); a prompt job has no time limit",
    )
    parser.add_argument("--remove", default="", metavar="ID", help="Remove a job")
    parser.add_argument("--pause", default="", metavar="ID", help="Pause a job")
    parser.add_argument("--resume", default="", metavar="ID", help="Resume a job")
    parser.add_argument("--run", default="", metavar="ID", help="Run a job now")
    if len(sys.argv) <= 1:
        parser.print_usage()
        sys.exit(1)
    args = parser.parse_args()

    if args.daemon or args.tick:
        try:
            if args.daemon:
                logging.basicConfig(level=logging.INFO)
                print(f"kiss-cron scheduler running (every {args.interval:g}s); Ctrl-C to stop")
                adopt_previous_home_jobs()
                run_scheduler(threading.Event(), args.interval)
            else:
                print(f"ran {tick()} job(s)")
        except KeyboardInterrupt:
            _stop_runs()
            raise
    elif args.list:
        print(cron_job("list"), end="")
    elif args.create:
        print(
            cron_job(
                "create",
                name=args.create,
                prompt=args.prompt,
                command=args.command,
                schedule=args.schedule,
                deliver=args.deliver,
                model_name=args.model,
                until_delivered=args.until_delivered,
                work_dir=args.work_dir,
                timeout=args.timeout,
            ),
            end="",
        )
    elif args.remove:
        print(cron_job("remove", job_id=args.remove), end="")
    elif args.pause:
        print(cron_job("pause", job_id=args.pause), end="")
    elif args.resume:
        print(cron_job("resume", job_id=args.resume), end="")
    elif args.run:
        print(cron_job("run_now", job_id=args.run), end="")
    else:
        print("Nothing to do: pass --daemon, --tick, --list, --create, "
              "--remove, --pause, --resume, or --run")
        sys.exit(1)


if __name__ == "__main__":
    main()
