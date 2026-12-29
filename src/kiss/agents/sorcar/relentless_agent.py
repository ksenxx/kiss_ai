# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Base relentless agent with smart continuation for long tasks."""

from __future__ import annotations

import getpass
import html
import logging
import os
import platform
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, NoReturn, cast
from uuid import uuid4

import yaml

from kiss.agents.sorcar.handoff_digest import handoff_digest
from kiss.agents.sorcar.useful_tools import remap_vanished_worktree
from kiss.core import config as config_module
from kiss.core import guest, user_context
from kiss.core.base import Base
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import (
    BudgetExceededError,
    ContextWindowExceededError,
    KISSError,
)
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.llm_reply import LLMReply
from kiss.core.locked import locked_call
from kiss.core.models.model import SYSTEM_CACHE_BREAK, Attachment, plain_io
from kiss.core.printer import Printer
from kiss.core.stop_signal import get_thread_stop_event
from kiss.core.tool_verdict import Verdict
from kiss.core.utils import (
    coerce_bool,
    default_route_ip,
    finish,
    read_bytes_if_file,
    substitute_prompt_args,
)

logger = logging.getLogger(__name__)


class _UsageEvent(NamedTuple):
    """One immutable, append-once record in a task's usage ledger.

    The whole accounting state lives in an APPEND-ONLY list of these
    records (see :attr:`_UsageLedger.records`): committing a
    transaction is one ``list.append`` — a single atomic C call, so an
    asynchronously injected exception (``PyThreadState_SetAsyncExc``,
    used by the server's stop watchdog) can only land before or after
    the append, never inside it.  The list is never swapped, cut or
    reordered within its epoch (round-7 hardening), so THE APPEND IS
    THE WHOLE COMMIT: the instant it returns, the record is visible to
    every later reader, forever — there is no confirmation step whose
    interruption could strand a committed record, and no compaction
    window in which a committed record is invisible.

    Deduplication identity (``source``):

    * ``source=None`` marks a ONE-SHOT adjustment (a fan-out totals
      bank, a TTS synthesis bank, a property-setter overwrite delta).
      Its producer appends it at most once, so it needs no identity:
      every keyless record counts, and compaction folds it without
      retaining anything.
    * A RETRYABLE transaction carries its producer's stable ``source``:
      a session bank is ``_session_key(executor)``, a classifier fold
      is ``"classifier:<invocation>"``.  A retry after an injected
      stop re-appends the SAME source with the same values, and
      readers count each source once (first record wins) while
      summing (:func:`_ledger_totals`).
    """

    source: str | None
    budget: float
    tokens: int
    steps: int


class _SeenSources:
    """Immutable set of the retryable sources of the folded ledger records.

    Compaction must remember every retryable source it has ever
    folded, so a late retry duplicate of a folded record still
    deduplicates.  Round 6 showed that keeping this as one flat
    ``frozenset`` of every historical key made compaction quadratic
    (each fold copied the whole set).  The sources are instead stored
    as a tuple of plain set LEVELS, newest last: :meth:`including`
    adds a fold's newly-seen sources as one new level and then
    coalesces adjacent levels while the older of the two holds at most
    twice the entries of the newer — the classic geometric-merge
    discipline, which keeps the level count O(log #sources) and bounds
    the TOTAL merge work over an epoch by O(#sources * log #sources).
    No fold ever copies the whole historical state again.

    Instances are immutable after construction (levels are private to
    the compaction that built them until published inside a
    :class:`_LedgerView`), so readers on any thread can consult a
    published set without locks.
    """

    __slots__ = ("levels",)

    def __init__(self, levels: tuple[set[str], ...] = ()) -> None:
        """Wrap *levels* (newest last); each set is owned exclusively.

        Args:
            levels: Disjoint source sets, oldest first.  Callers hand
                over ownership: the sets are never mutated afterwards.
        """
        self.levels = levels

    def __contains__(self, source: str) -> bool:
        """Return whether a record of *source* has been folded.

        Args:
            source: The producer's stable transaction source.
        """
        for level in self.levels:
            if source in level:
                return True
        return False

    def including(self, delta: set[str]) -> _SeenSources:
        """Return a new set that also holds *delta* (the newest sources).

        Args:
            delta: Newly folded sources, none of them in this set; the
                caller hands over ownership of the set.

        Returns:
            ``self`` when *delta* is empty, else a new immutable set.
        """
        if not delta:
            return self
        levels = [*self.levels, delta]
        while len(levels) >= 2 and len(levels[-2]) <= 2 * len(levels[-1]):
            newer = levels.pop()
            levels.append(levels.pop() | newer)
        return _SeenSources(tuple(levels))


class _LedgerView(NamedTuple):
    """The immutable folded state of one usage-ledger epoch.

    Compaction (:meth:`RelentlessAgent._maybe_compact`) sums
    ``records[:fold_index]`` into one of these and publishes it with a
    SINGLE ``STORE_ATTR`` — the only mutation compaction performs, so
    an asynchronously injected stop anywhere in compaction leaves
    either the old complete view or the new complete view, never a
    torn or record-losing intermediate state.  ``seen`` carries the
    folded retryable sources (see :class:`_SeenSources`) so a retry
    duplicate of a folded record still counts once.
    """

    budget: float
    tokens: int
    steps: int
    fold_index: int
    seen: _SeenSources


_EMPTY_VIEW = _LedgerView(0.0, 0, 0, 0, _SeenSources())

#: Compaction threshold: when an epoch's unfolded suffix
#: (``records[view.fold_index:]``) reaches this length, the next
#: commit folds it into the view.  Reads are therefore O(threshold)
#: — never O(records ever appended) — and repeated adjustments (one
#: ledger append + one totals read each) cost O(n * threshold)
#: instead of quadratic O(n^2).
_COMPACTION_THRESHOLD = 200

# Serializes "snapshot the task's banked totals, publish them as printer
# offsets" across its two writers: the session-start rebase on the agent
# thread (:meth:`RelentlessAgent._set_printer_offsets`) and a finished
# child's fold on its own thread (``sorcar_agent._attribute_sub_usage``).
# Each writer takes its snapshot INSIDE the lock, so publishes land in
# snapshot order and the offsets never decrease; a snapshot taken
# outside it could be published after a newer, larger one and leave the
# tab under-counting the child's spend for the whole session.  Only
# ledger reads and the printer's own lock are taken under it, so no
# caller can deadlock on it.  Taken through ``locked_call`` (hence
# reentrant, though never taken reentrantly): on the task thread a
# stop's injected interrupt can leak a plain ``with``.
_OFFSET_PUBLISH_LOCK = threading.RLock()


class _UsageLedger:
    """One accounting epoch: an append-only record list plus a folded view.

    The agent's ``_usage_ledger`` attribute always points at one of
    these; :meth:`RelentlessAgent.reset_usage` swaps in a fresh
    instance with a single ``STORE_ATTR`` (the epoch boundary).  The
    instance itself is the EPOCH TOKEN: a sub-task or side call
    captures it when it starts and its fold commits INTO that exact
    object (:meth:`RelentlessAgent._attribute_usage`'s *epoch*
    argument), so a reset racing the fold can never route a prior
    epoch's spend into the current one.

    Mutation protocol (lock-free for writers, single-store for
    compaction):

    * A writer commits by appending one immutable :class:`_UsageEvent`
      to :attr:`records` — one atomic ``list.append``, which IS the
      whole commit.  :attr:`records` is never replaced, truncated or
      reordered within the epoch, so a committed record can never
      become invisible and a writer can never append into a discarded
      list.
    * Compaction publishes one new :class:`_LedgerView` — a single
      ``STORE_ATTR`` — and touches nothing else.  A reader loads
      ``view`` once and sums ``records[view.fold_index:]`` on top of
      it; the view's totals cover exactly ``records[:fold_index]``, a
      fixed prefix of an append-only list, so EVERY interleaving of
      reads, commits, compactions and injected stops observes exact
      totals.
    * Concurrent compactions are serialized by a non-blocking
      ``compaction_lock.acquire(False)``: a loser simply skips (a
      later commit retries).  The lock is never blocked on, so no
      unwind order can deadlock; if an injected stop leaks it, this
      epoch merely stops compacting (reads degrade to O(records),
      still exact) and the next epoch starts fresh.

    Memory: the epoch retains every record it ever banked (a small
    immutable tuple each) plus one ``seen`` entry per retryable
    source.  Both are linear in real work done — a record per
    committed transaction, a ``seen`` entry per session / keyed
    charge / classifier invocation — and the epoch is dropped
    whole at the next ``reset_usage()``.  Read time stays
    O(:data:`_COMPACTION_THRESHOLD`) and cumulative compaction time is
    O(n log n) in the number of events (see :class:`_SeenSources`),
    never the round-6 quadratic full-key-set copy.
    """

    __slots__ = ("view", "records", "compaction_lock")

    def __init__(self) -> None:
        """Create an empty epoch."""
        self.view: _LedgerView = _EMPTY_VIEW
        self.records: list[_UsageEvent] = []
        self.compaction_lock = threading.Lock()


def _session_key(agent: Base) -> str:
    """Return the stable, process-unique banking key for *agent*.

    Assigned on first use through ``dict.setdefault`` — one atomic C
    call — so a banking retry (``perform_task``'s ``except
    BaseException`` re-bank after an injected stop) and a concurrent
    reader on another thread always observe the SAME key for one
    session, and duplicate ledger records deduplicate on read.  A
    ``uuid4`` hex never collides across executors, unlike ``id()``,
    which the allocator reuses after garbage collection; the key also
    stays valid after the executor is collected, so banked executors
    are never pinned in memory.
    """
    key = agent.__dict__.get("_usage_session_key")
    if key is None:
        key = agent.__dict__.setdefault("_usage_session_key", uuid4().hex)
    return str(key)


def _fold_helper_spend(agent: Base) -> None:
    """Fold *agent*'s helper spend (``KISSAgent._settle_helper_usage``) before banking it.

    ``KISSAgent.run`` folds it on every exit, but a stop can interrupt
    that fold; it bills each helper dollar exactly once however often
    it runs, so the session bank and its stop retry both fold first.
    It is the session's last billing: what a helper credits later is
    charged through the agent's ``late_helper_charge_hook``.
    Called on the agent's own thread only (the fold is not concurrent).
    """
    fold = getattr(agent, "_settle_helper_usage", None)
    if callable(fold):
        fold()


def _session_usage(agent: Base) -> tuple[float, int, int]:
    """Return a session executor's ``(budget, tokens, steps)`` triple.

    ONE coherent snapshot when the executor publishes one
    (:meth:`KISSAgent.usage_snapshot` stores its whole triple as one
    immutable record), so a reader on another thread — the bank at
    session end, the daemon's live usage pollers — can never pair one
    response's tokens with the pre-response cost.  A plain
    :class:`Base` is read field by field; its third field is the
    session's ``step_count``.

    Args:
        agent: The session executor to read.

    Returns:
        The executor's ``(budget, tokens, steps)``.
    """
    snapshot = getattr(agent, "usage_snapshot", None)
    if callable(snapshot):
        budget, tokens, steps = cast("tuple[float, int, int]", snapshot())
    else:
        budget, tokens, steps = agent.budget_used, agent.total_tokens_used, agent.step_count
    return float(budget or 0.0), int(tokens or 0), int(steps or 0)


def _ledger_totals(ledger: _UsageLedger) -> tuple[float, int, int]:
    """Sum one ledger epoch into ``(budget, tokens, steps)``.

    Loads ``ledger.view`` ONCE, then slices the unfolded suffix
    ``records[view.fold_index:]`` (one atomic C call) and sums it on
    top of the view's totals.  The view's totals cover EXACTLY
    ``records[:fold_index]``, a fixed prefix of a list that is only
    ever appended to — never swapped, cut or reordered — so the pair
    is coherent under every interleaving: a concurrent compaction
    publishing a newer view does not disturb this read (it uses the
    view it loaded), and a concurrent append only extends the suffix
    with complete transactions.

    Duplicate retryable records — retries re-appending the same
    ``source`` — count once: a suffix record is skipped when its
    source is already folded (``view.seen``) or carried by an earlier
    suffix record.  Keyless one-shot records all count; their
    producers append them at most once.

    Cost: O(len(suffix)) time per read; compaction keeps that below
    roughly :data:`_COMPACTION_THRESHOLD` (plus whatever raced in
    since the last fold), so a read never scales with the number of
    records EVER appended to the epoch.
    """
    budget, tokens, steps, _banked = _ledger_totals_and_banked(ledger, None)
    return budget, tokens, steps


def _ledger_totals_and_banked(
    ledger: _UsageLedger, session_key: str | None
) -> tuple[float, int, int, bool]:
    """:func:`_ledger_totals` plus whether *session_key* is banked in the SAME prefix.

    The membership answer and the totals come from one ``view`` load
    and one suffix slice, so a reader adding a live session's spend on
    top can tell whether these totals already include that session —
    the handoff in ``perform_task`` banks the session before dropping
    it from ``_current_executor``, and a sum of "banked + live" taken
    in between would otherwise count it twice.

    Args:
        ledger: The epoch to sum.
        session_key: A :func:`_session_key`, or ``None`` to skip the check.

    Returns:
        ``(budget, tokens, steps, banked)``.
    """
    view = ledger.view
    budget, tokens, steps, _delta, banked = _fold_suffix(
        ledger.records[view.fold_index :], view, session_key
    )
    return budget, tokens, steps, banked


def _fold_suffix(
    events: list[_UsageEvent], view: _LedgerView, session_key: str | None
) -> tuple[float, int, int, set[str], bool]:
    """Sum *events*, the unfolded suffix after *view*, on top of the view's totals.

    This is THE dedup rule of the ledger, shared by every reader
    (:func:`_ledger_totals_and_banked`) and by the compactor
    (:meth:`RelentlessAgent._maybe_compact`): a sourced event counts
    only when its source is neither in ``view.seen`` nor carried by an
    earlier event of *events*; unsourced events always count.

    Args:
        events: ``records[view.fold_index:]`` (or a prefix of it).
        view: The :class:`_LedgerView` whose totals the events extend.
        session_key: A :func:`_session_key`, or ``None`` to skip the
            banked check.

    Returns:
        ``(budget, tokens, steps, delta, banked)``: the extended totals,
        the sources of the events that counted (what a compactor adds
        to ``view.seen``), and whether *session_key* appears in
        ``view.seen`` or in *events*.
    """
    budget = view.budget
    tokens = view.tokens
    steps = view.steps
    seen = view.seen
    banked = session_key is not None and session_key in seen
    delta: set[str] = set()
    for event in events:
        source = event.source
        if source is not None:
            if source == session_key:
                banked = True
            if source in seen or source in delta:
                continue
            delta.add(source)
        budget += event.budget
        tokens += event.tokens
        steps += event.steps
    return budget, tokens, steps, delta, banked


def publish_usage_offsets(agent: RelentlessAgent, printer: Any) -> None:
    """Publish *agent*'s banked totals as *printer*'s usage offsets.

    The printer adds its per-task offsets to every session-relative
    event, so the UI shows the task's cumulative usage.  The two
    writers — the session-start rebase on the agent thread
    (:meth:`RelentlessAgent._set_printer_offsets`) and a finished
    child's fold on its own thread
    (``sorcar_agent._attribute_sub_usage``) — both call this under
    :data:`_OFFSET_PUBLISH_LOCK`, so publishes land in snapshot order
    and the offsets never decrease.

    The offsets belong to the agent's own task: a fold runs on
    whatever thread finished the child (a dispatch job thread, the
    ``/update`` worker, a server thread), whose thread-keyed setters
    would file them under that thread's task, so the agent's persisted
    task is named when it has one (``last_task_id``) and the printer
    can take a task id (``set_usage_offsets``); otherwise the plain
    setters serve (a console printer, an agent without a task row).

    Args:
        agent: The agent whose ledger totals are published.
        printer: Its printer.
    """
    budget, tokens, steps = agent.usage_snapshot()
    task_id = str(getattr(agent, "last_task_id", "") or "")
    set_offsets = getattr(printer, "set_usage_offsets", None)
    if task_id and callable(set_offsets):
        set_offsets(task_id, budget, tokens, steps)
    else:
        printer.budget_offset = budget
        printer.tokens_offset = tokens
        printer.steps_offset = steps


TASK_PROMPT = """
{task_description}

{previous_progress}
"""

#: Everything up to the cache-break marker is identical for every task of a
#: Sorcar daemon (the base system prompt precedes it); the work dir, PID
#: and Task Settings that follow vary per task.  The Anthropic adapter
#: caches the prefix as one block (see ``SYSTEM_CACHE_BREAK``);
#: :meth:`RelentlessAgent._framework_instructions` says where the user's
#: AGENTS.md goes.
IMPORTANT_INSTRUCTIONS = (
    """
# MOST IMPORTANT INSTRUCTIONS
- **If the task is not complete and you are at risk of running out of context \
length, you MUST call finish(success=False, is_continue=True, \
summary_in_html="precise chronologically-ordered list of things the agent did \
with the reason for doing that along with relevant code snippets, formatted \
as HTML (e.g. <ol>, <p>, <pre><code>), never Markdown")**
- The summary_in_html argument of finish MUST always be formatted as HTML.
"""
    + SYSTEM_CACHE_BREAK
    + """{work_dir_line}\
- Current process PID: {current_pid} — NEVER kill this process.
"""
)

#: The ``IMPORTANT_INSTRUCTIONS`` work-dir line.  A container run from an
#: image bind-mounts ``work_dir`` at the same path and starts the
#: container there, so the line holds inside the container too.
WORK_DIR_LINE = "- Work dir: {work_dir}\n"

#: The work-dir line when the tools run in a container that does not mount
#: ``work_dir`` (an attached ``container:<id>`` owned by the caller): naming
#: the host path would point the model at files it cannot reach, so the line
#: names the container's own working directory and says which facts of the
#: prompt describe this machine instead.  An exec bridge that could not
#: determine its working directory has none to name; the line then says so.
CONTAINER_WORK_DIR_LINE = (
    "- Work dir: {work_dir}, inside the container that your shell and file tools "
    "run in (every Bash call is a fresh shell started there). This machine's "
    "files and git repository are not visible in the container, so the "
    "rules above about git worktrees and PROGRESS.md do not apply, and the "
    "user, IP address, OS and machine lines of Task Settings describe this "
    "machine, not the container.\n"
)

#: The line naming the container's CPU and memory limits, when it has any:
#: inside it ``nproc`` and ``/proc`` report the host's cores and memory, so
#: without the line the model sizes builds and thread pools for the host
#: (``make -j80`` in a 1-CPU, 2 GB container thrashes and runs out of memory).
CONTAINER_LIMITS_LINE = (
    "- Container limits: {limits}. `nproc` and /proc show the host's cores and "
    "memory, not these limits: size `make -j`, worker pools and library thread "
    "counts (OMP_NUM_THREADS, torch.set_num_threads) to the limits, because "
    "oversubscribing them makes builds and numeric code many times slower and can "
    "run out of memory.\n"
)

TASK_SETTINGS_HEADER = "\n# Task Settings\n"


_DEFAULT_WORK_DIR_PARENT = f"workdir-{os.getpid()}-{uuid4().hex[:12]}"
"""This process's folder of the agents' temp directory that holds its default work dir."""


def resolve_work_dir(work_dir: str | None) -> str:
    """The absolute working directory a run with this ``work_dir`` argument uses.

    ``None`` or ``""`` means ``<kiss-tmp>/workdir-<pid>-<random>/kiss_workdir``:
    a directory of this process's own in the agents' temp directory
    (:func:`~kiss.core.kiss_tmp.kiss_tmp_dir`), the same for every run of
    the process.  The directory is not created here;
    :meth:`RelentlessAgent._reset` does that when the run starts.

    A *work_dir* inside a ``.kiss-worktrees/kiss_wt-*`` worktree that has
    already been torn down (a finished worktree task's ``work_dir`` handed
    to a follow-up run) is remapped to the parent repository
    (:func:`~kiss.agents.sorcar.useful_tools.remap_vanished_worktree`), so
    ``_reset``'s ``mkdir`` never resurrects the removed worktree directory.

    Args:
        work_dir: The ``work_dir`` argument of :meth:`RelentlessAgent.run`.
    """
    if not work_dir:
        return str((kiss_tmp_dir() / _DEFAULT_WORK_DIR_PARENT / "kiss_workdir").resolve())
    return str(remap_vanished_worktree(Path(work_dir).resolve()))


def container_limits_line(cpus: float | None, memory_bytes: int | None) -> str:
    """The :data:`CONTAINER_LIMITS_LINE` for these limits, ``""`` when neither is set.

    Args:
        cpus: The container's CPU limit, or ``None``.
        memory_bytes: The container's memory limit in bytes, or ``None``.

    Returns:
        The prompt line, or ``""``.
    """
    parts = []
    if cpus:
        parts.append(f"{cpus:g} CPU{'' if cpus == 1 else 's'}")
    if memory_bytes:
        parts.append(f"{memory_bytes / 2**30:.3g} GiB of memory")
    return CONTAINER_LIMITS_LINE.format(limits=" and ".join(parts)) if parts else ""


#: Consecutive continuation sessions that made no progress — no tool
#: call other than ``finish``, or a summary identical to the previous
#: session's — after which :meth:`RelentlessAgent.perform_task` stops
#: instead of spending the remaining sub-sessions on the same stall.
MAX_ZERO_PROGRESS_SESSIONS = 2

#: Budget cap (USD) a run falls back to when the caller states none.
DEFAULT_MAX_BUDGET = 200.0

#: Model a run falls back to when the caller states none.
DEFAULT_MODEL_NAME = "claude-opus-4-6"

CONTINUATION_PROMPT = """
# Task Progress (Continuation {continuation_number})

{progress_text}
{state_text}
# Continue
- Complete the rest of the task.
- **DON'T** redo completed work.
- If you have been retrying the same approach without progress, step back \
and rethink the strategy from scratch.
"""

SUMMARIZER_PROMPT = """
# Summarizer

A session of a task ended before the task did ({reason}). The next session \
continues from your summary. Below is a scripted digest of the ended session: \
the task, the progress summaries it wrote, the files it wrote, its last failing \
tool calls and its last tool calls with the start of each result.

{digest}

# Instructions
- From the digest alone (you have no other tool), write a precise \
chronologically-ordered account of what the session did and why, what is \
done, what failed or is still open, and what the next session should do \
first, with file paths and relevant code snippets.
- Format the summary as HTML (e.g. <ol>, <p>, <pre><code>), never Markdown.
- Call finish(result="detailed summary of work done so far, in HTML") once.
"""

SUMMARIZER_MAX_STEPS = 3


class SummarizerFinish:
    """The failed-session summarizer's ``finish`` tool.

    The summarizer's result IS the failed session's continuation result,
    and its terminal ``result`` printer event is the one the chat
    page shows for it.  The built-in plain-text ``finish(result)``
    would emit that event with the HTML summary as bare ``text`` (no
    ``summary`` / ``is_continue`` keys), which the chat page renders
    escaped, tags and all.  This ``finish`` keeps the summarizer's simple
    ``result`` signature but returns the structured continuation
    contract (``success=False, is_continue=True``, HTML summary), so the
    event renders like every other "Status: Continue" result panel.
    """

    @staticmethod
    def finish(result: str) -> str:
        """Finish the summary with the work done so far.

        Args:
            result: A precise chronologically-ordered account of the work
                done so far, formatted as HTML (never Markdown).

        Returns:
            The structured continuation result (YAML with ``success``,
            ``is_continue`` and ``summary`` keys).
        """
        return finish(False, True, result)


MAX_PROGRESS_CHARS = 60_000


def _nonempty(value: str) -> str:
    """*value* stripped, or ``"unknown"`` when nothing remains.

    ``platform.uname()`` reports fields it cannot determine as ``""``
    (per its documented contract); this keeps such fields readable.

    Args:
        value: A possibly empty host-identification field.

    Returns:
        The stripped value, or ``"unknown"`` if it is empty.
    """
    return value.strip() or "unknown"


def _host_settings() -> dict[str, str]:
    """User and host identification for the "# Task Settings" section.

    Returns:
        Label → value pairs for the unix user name, the machine's
        primary IP address, the OS name and release, and the machine's
        hostname and hardware architecture.  For a guest of the machine
        (:mod:`kiss.core.user_context`) the user is the guest's address,
        not the OS account the daemon runs under, and the guest's home
        folder is named.
    """
    ctx = user_context.current()
    try:
        user = ctx.user if ctx is not None else getpass.getuser()
    except OSError:
        user = "unknown"
    uname = platform.uname()
    settings = {
        "User id": _nonempty(user),
        "IP address": default_route_ip() or "unknown",
        "OS": f"{_nonempty(uname.system)} {_nonempty(uname.release)}",
        "Machine info": f"{_nonempty(uname.node)} ({_nonempty(uname.machine)})",
    }
    if ctx is not None:
        settings["Home folder"] = str(ctx.home)
    return settings


def _capped_progress_text(summaries: list[str]) -> str:
    """Join attempt summaries newest-last, keeping the total within ``MAX_PROGRESS_CHARS``.

    The most recent summaries are the most relevant for continuing the
    task, so older ones are dropped first.  When any are dropped, a note
    stating how many were omitted is prepended.

    Args:
        summaries: All prior session summaries, oldest first.

    Returns:
        Markdown text of "### Attempt N" sections separated by
        ``\\n\\n---\\n\\n``, at most ``MAX_PROGRESS_CHARS`` characters of
        summary content, possibly preceded by an omission note.
    """
    separator = "\n\n---\n\n"
    budget = MAX_PROGRESS_CHARS - 200
    sections = [f"### Attempt {i + 1}\n{s}" for i, s in enumerate(summaries)]
    kept: list[str] = []
    total = 0
    for section in reversed(sections):
        if len(section) > budget:
            section = section[:budget] + "\n(...summary truncated.)"
        cost = len(section) + len(separator)
        if kept and total + cost > budget:
            break
        kept.append(section)
        total += cost
    kept.reverse()
    omitted = len(sections) - len(kept)
    if omitted > 0:
        kept.insert(0, f"({omitted} earlier attempt summaries omitted.)")
    return separator.join(kept)


def _prior_sessions_section(summaries: list[str]) -> str:
    """Join prior session summaries into "<h3>Previous Session N</h3>" HTML sections."""
    return "\n\n---\n\n".join(
        f"<h3>Previous Session {i + 1}</h3>\n{s}" for i, s in enumerate(summaries)
    )


def _build_exhaustion_summary(summaries: list[str], banner: str) -> str:
    """Compose the merged multi-session summary of a task's final result.

    The banner (``"Task failed after N sub-sessions"`` on exhaustion, the
    ``<h3>Final Session</h3>`` summary on a normal finish) is appended
    AFTER a "<h3>Previous Session N</h3>" section when any prior
    session summaries exist. This layout matches the front-end
    (``finalSessionSummary`` in ``main.js``): it splits on the
    trailing ``\\n\\n---\\n\\n`` separator and shows the banner alone as
    the ``Result`` panel; the prior sessions stay in the stored result
    but are not shown.

    Args:
        summaries: Prior session summaries (from ``is_continue=True``
            returns), in chronological order. May be empty when the
            very first session was already exhausted (single-session
            exhaustion → banner-only).
        banner: The final session's own summary or the exhaustion message.

    Returns:
        The full summary string suitable for the ``summary`` field of a
        ``type="result"`` event.
    """
    if not summaries:
        return banner
    return f"{_prior_sessions_section(summaries)}\n\n---\n\n{banner}"


# The usage-info block ``KISSAgent._execute_step`` appends to every
# model-role trajectory message; noise in a partial result.  Only the
# LAST fenced block is the framework's: the model's own narration may
# contain ```text fences too.
_USAGE_BLOCK_RE = re.compile(r"\n```text\n(?:(?!```text\n).)*```\n?$", re.DOTALL)

# How much of the executor's trajectory a partial result quotes.
PARTIAL_RESULT_MAX_STEPS = 8
PARTIAL_RESULT_MAX_CHARS_PER_STEP = 600


def _partial_result_html(
    executor: KISSAgent | None,
    exc: BaseException,
    budget_used: float,
    max_budget: float,
    total_steps: int,
) -> str:
    """Describe the work *executor* did before *exc* ended its run, as HTML.

    Used when a sub-agent runs out of budget: instead of the bare
    ``Task failed`` the parent used to get — losing every step the
    child took — the parent receives the child's own account of its
    progress: the model's most recent trajectory messages (its
    narration plus the tool calls it made), oldest first.

    Args:
        executor: The session that was running when the budget ran out,
            or ``None`` when it ran out between sessions.
        exc: The budget error that ended the run.
        budget_used: The sub-agent's cumulative spend in USD (all
            sessions, nested sub-agents included).
        max_budget: The sub-agent's budget cap in USD.
        total_steps: The sub-agent's cumulative step count.

    Returns:
        An HTML fragment: a heading, a one-paragraph explanation, and
        the quoted trajectory tail (when there is one).
    """
    heading = f"<h3>Partial result: {html.escape(str(exc))}</h3>"
    if executor is None:
        return heading + (
            "<p>The sub-agent's budget ran out between sessions, before "
            "the next session could start.  Only the previous sessions' "
            "summaries exist; the task is incomplete.</p>"
        )
    steps = [
        _USAGE_BLOCK_RE.sub("", str(m["content"])).strip()
        for m in executor.messages
        if m.get("role") == "model"
    ]
    tail = steps[-PARTIAL_RESULT_MAX_STEPS:]
    items = []
    for text in tail:
        if len(text) > PARTIAL_RESULT_MAX_CHARS_PER_STEP:
            text = text[:PARTIAL_RESULT_MAX_CHARS_PER_STEP] + " …"
        items.append(f"<li><pre>{html.escape(text)}</pre></li>")
    omitted = len(steps) - len(tail)
    parts = [
        heading,
        f"<p>The sub-agent spent ${budget_used:.4f} of its "
        f"${max_budget:.4f} budget in {total_steps} steps "
        "and was stopped before it called finish.  Below is its own account "
        "of the work so far, oldest first; it is incomplete and unverified.</p>",
    ]
    if items:
        if omitted > 0:
            parts.append(f"<p>({omitted} earlier steps omitted.)</p>")
        parts.append("<ol>" + "".join(items) + "</ol>")
    return "".join(parts)


class _SessionAgent(KISSAgent):
    """The agent of one session of a task: a session's executor, or the summarizer.

    Its budget is what the task's budget leaves it, worked out at every
    limit check from the task's budget as it is then
    (:meth:`RelentlessAgent.set_max_budget` may have changed it since
    the session started).  The ``max_budget`` its run is given is that
    allowance at the start, which its trajectory file and step log show.
    """

    def __init__(
        self, name: str, task: RelentlessAgent, banked: float, floor: float = 0.0,
    ) -> None:
        """Initialize the agent of a session of *task*.

        Args:
            name: The name identifier for the agent.
            task: The agent whose task the session belongs to.
            banked: What the task had spent (USD) when the session started.
            floor: The least budget (USD) the session gets.
        """
        super().__init__(name)
        self._task = task
        self._banked = banked
        self._floor = floor

    def _budget_cap(self) -> float:
        """Return what the task's budget leaves this session now (USD)."""
        return max(self._floor, self._task.max_budget - self._banked)


class RelentlessAgent(Base):
    """Base agent with auto-continuation for long tasks."""

    work_dir: str = ""

    # The current usage-ledger epoch (see _UsageLedger).  Annotation
    # only: every access goes through _usage_ledger_object, which
    # creates the epoch lazily because Base.__init__ zeroes the
    # counters through the property setters BEFORE this class's
    # __init__ body runs.
    _usage_ledger: _UsageLedger

    def __init__(self, name: str) -> None:
        """Initialize the agent and its usage ledger.

        Args:
            name: The name identifier for the agent.
        """
        super().__init__(name)
        # The append-only accounting ledger (see :class:`_UsageEvent`
        # and :meth:`_accumulate_usage`).  The writers run on different
        # threads of the SAME agent: the agent thread
        # (:meth:`_accumulate_usage` at session end,
        # ``_attribute_sub_usage`` when a ``talk`` synthesis banks its
        # spend, :meth:`_reset` at run start,
        # ``_fold_classifier_usage`` in ``SorcarAgent.run``'s
        # ``finally``) and server threads (``task_update`` folding a
        # daemon sub-task's spend into its caller, ``commands`` killing
        # a job).  Each writer commits with one atomic
        # ``list.append`` of an immutable record, so no lock is needed
        # — nothing can deadlock on a stop-injected
        # ``KeyboardInterrupt`` and no writer can overwrite another's
        # commit.
        #
        # The ledger exists from construction, not only after
        # ``_reset``: ``Base.__init__`` above created it, empty, by
        # zeroing the counters through the property setters (zero
        # deltas append nothing), so the classifier-usage fold in
        # ``SorcarAgent.run``'s ``finally`` (and any other pre-``_reset``
        # failure path) can touch the counters before the first session.
        #
        # Per-run state, (re)assigned by :meth:`_reset`; the defaults
        # are what a reader (a server-thread usage poller, a test)
        # sees on an agent that never ran.
        self._current_executor: KISSAgent | None = None
        self.docker_image: str | None = None
        self.docker_manager: Any = None
        self.task_description: str = ""
        self.system_prompt: str = ""
        self.model_config: dict[str, Any] | None = None
        # The stop event of the thread running the task, resolved by
        # :meth:`_reset`; the shell tools and the trajectory summarizer
        # poll it so Stop kills a running command.
        self._stop_event: threading.Event | None = None
        # Hooks installed on every per-session executor (see
        # :class:`~kiss.core.kiss_agent.KISSAgent`).
        self.pre_step_hook: Callable[..., None] | None = None
        self.tool_call_guard: Callable[[str, dict[str, Any]], str | None] | None = None
        self.helper_charge_hook: Callable[[str, float, int, str], None] | None = None
        self.late_helper_charge_hook: Callable[[float, int, str, str], None] | None = None
        self.context_reset_hook: Callable[[], None] | None = None
        self.llm_call_hook: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None
        self.tool_call_hook: Callable[[str, dict[str, Any]], Verdict] | None = None
        self.llm_response_hook: Callable[[LLMReply], Verdict] | None = None
        # The run's ``compaction`` option (:meth:`run`), given to every
        # per-session executor.
        self.compaction: bool = True
        # Whether the run has the built-in toolset (``SorcarAgent.run``'s
        # *append_basic_tools*).
        self._append_basic_tools: bool = True

    def _reset(
        self,
        model_name: str | None,
        max_sub_sessions: int | None,
        max_steps: int | None,
        max_budget: float | None,
        work_dir: str | None,
        docker_image: str | None,
        printer: Printer | None = None,
        verbose: bool | None = None,
        model_config: dict[str, Any] | None = None,
    ) -> None:
        self.work_dir = resolve_work_dir(work_dir)
        Path(self.work_dir).mkdir(parents=True, exist_ok=True)

        self.max_sub_sessions = max_sub_sessions if max_sub_sessions is not None else 10000
        self.max_steps = max_steps if max_steps is not None else 10000
        self._begin_run_budget(max_budget)
        self.model_name = model_name if model_name is not None else DEFAULT_MODEL_NAME
        # With the name, never after it: a side channel reading the agent's
        # model (``model_snapshot``) must not pair the run's model with the
        # previous run's endpoint, nor with none.
        self.model_config = model_config
        self.verbose = verbose
        # One atomic ledger swap resets the three counters AND the
        # banked-session marks together (see reset_usage): a
        # server-thread attribution in flight (a daemon sub-task's
        # spend folded by ``task_update``) lands wholly in the old epoch
        # (discarded with it) or wholly in the new one — never a mixed
        # state, and never a torn triple.
        self._begin_run_usage_epoch()
        self._current_executor = None
        self.docker_image = docker_image
        self.docker_manager = None
        self.task_description = ""
        self.system_prompt = ""
        self.pre_step_hook = None
        self.tool_call_guard = None
        self.helper_charge_hook = None
        self.late_helper_charge_hook = None
        self.context_reset_hook = None
        self.llm_call_hook = None
        self.tool_call_hook = None
        self.llm_response_hook = None
        self.compaction = True
        # The thread's own binding first (the daemon binds one per
        # task thread), then the JSON printer's thread-local, a view
        # over the same storage.  Resolved once here so every user —
        # the shell tools, the docker manager, the summarizer — polls
        # the same event.
        tl = getattr(printer, "_thread_local", None) if printer else None
        self._stop_event = get_thread_stop_event() or (
            getattr(tl, "stop_event", None) if tl else None
        )
        self.set_printer(printer, verbose=verbose)

    @property
    def budget_used(self) -> float:
        """Cumulative USD spend banked so far (see :class:`_UsageEvent`)."""
        return _ledger_totals(self._usage_ledger_object())[0]

    @budget_used.setter
    def budget_used(  # pyright: ignore[reportIncompatibleVariableOverride]
        self,
        value: float,
    ) -> None:
        # Overrides Base's plain attribute with a property on purpose;
        # see _overwrite_usage.
        self._overwrite_usage(0, float(value))

    @property
    def total_tokens_used(self) -> int:
        """Cumulative tokens banked so far (see :class:`_UsageEvent`)."""
        return _ledger_totals(self._usage_ledger_object())[1]

    @total_tokens_used.setter
    def total_tokens_used(  # pyright: ignore[reportIncompatibleVariableOverride]
        self,
        value: int,
    ) -> None:
        # Deliberate property-over-attribute override; see budget_used.
        self._overwrite_usage(1, int(value))

    @property
    def total_steps(self) -> int:
        """Cumulative steps banked so far (see :class:`_UsageEvent`)."""
        return _ledger_totals(self._usage_ledger_object())[2]

    @total_steps.setter
    def total_steps(self, value: int) -> None:
        # Deliberate property-over-attribute override; see budget_used.
        self._overwrite_usage(2, int(value))

    def _overwrite_usage(self, field: int, value: float) -> None:
        """Append the delta that makes usage counter *field* equal *value*.

        The counters are DERIVED from the append-only ledger, so an
        absolute overwrite appends the delta that makes the derived
        total equal *value*.  A concurrent attribution's append
        linearizes AFTER the overwrite (set-then-add) — never a torn
        or lost state.  Concurrent absolute overwrites of the SAME
        field are not serialized against each other; the production
        writers (Base.__init__, the server's pre-run zeroing for plain
        agents) are single-threaded, and multi-field zeroing goes
        through the atomic reset_usage instead.

        Args:
            field: The counter's index in :func:`_ledger_totals`: 0
                (budget), 1 (tokens) or 2 (steps).
            value: The counter's new absolute value.
        """
        ledger = self._usage_ledger_object()
        delta = value - _ledger_totals(ledger)[field]
        if delta:
            deltas = [0.0, 0, 0]
            deltas[field] = delta
            self._commit_usage_event(ledger, _UsageEvent._make((None, *deltas)))

    def _usage_ledger_object(self) -> _UsageLedger:
        """Return the current ledger epoch, creating it lazily.

        Lazy because ``Base.__init__`` zeroes the counters through the
        property setters before ``RelentlessAgent.__init__`` runs.
        ``dict.setdefault`` is one atomic C call, so two racing first
        touches always share one epoch.
        """
        ledger = self.__dict__.get("_usage_ledger")
        if ledger is None:
            ledger = self.__dict__.setdefault("_usage_ledger", _UsageLedger())
        return cast("_UsageLedger", ledger)

    def _usage_epoch(self) -> _UsageLedger:
        """Return the current epoch token (the ledger object itself).

        A producer that can outlive its task — a ``run_agent`` job, a
        side channel, a side call — captures this token when it starts
        and later commits INTO the captured object
        (:meth:`_attribute_usage`'s *epoch* argument), so spend made
        under a PRIOR epoch can never be attributed to the current one
        (``reset_usage`` swaps the token, and a late commit lands in
        the discarded object).
        """
        return self._usage_ledger_object()

    def _commit_usage_event(self, ledger: _UsageLedger, event: _UsageEvent) -> None:
        """Append *event* to *ledger* — one atomic, irrevocable commit.

        The single ``list.append`` IS the whole commit: *ledger*'s
        records list is never swapped, truncated or reordered within
        its epoch, so the record is visible to every later reader the
        instant the append returns and stays visible forever.  There
        is no confirmation step, no re-append, and no drain — an
        asynchronously injected stop lands strictly before the commit
        (no trace; a keyed producer's retry re-appends the identical
        record) or strictly after it (the record is durably counted;
        a keyed retry deduplicates on read).  A reset swaps the whole
        ledger object, never this list, so a commit racing a reset
        linearizes before it and dies with the old epoch — by design.

        After the commit, this opportunistically folds the epoch when
        the unfolded suffix has grown past the threshold; folding is
        pure maintenance (see :meth:`_maybe_compact`) and interrupting
        it loses nothing.
        """
        ledger.records.append(event)
        if len(ledger.records) - ledger.view.fold_index >= _COMPACTION_THRESHOLD:
            self._maybe_compact(ledger)

    def _maybe_compact(self, ledger: _UsageLedger) -> None:
        """Fold *ledger*'s unfolded suffix into its view, bounding reads.

        Serialized by a NON-BLOCKING ``compaction_lock.acquire(False)``
        — a losing caller returns immediately (some later commit will
        compact), so no unwind order can block or deadlock.  Under the
        lock, the fold sums ``records[view.fold_index:n]`` exactly as
        a reader would (dedup against ``view.seen`` and within the
        slice) and then publishes ONE new
        :class:`_LedgerView` with a single ``STORE_ATTR``.  The
        records list is NOT touched, so:

        * a reader that loaded the old view keeps summing the old
          suffix — exact;
        * a reader that loads the new view sums the shorter suffix on
          top of the folded totals — exact;
        * an injected stop anywhere in this method leaves the old
          complete view published and every record still in place —
          nothing is ever lost, and the next commit simply re-folds.

        Cumulative fold time over an epoch is O(n log n) in the number
        of events: each event is summed in exactly one fold (folds
        cover disjoint slices) and the folded source set merges
        geometrically (:class:`_SeenSources`) instead of copying the
        whole historical key set each time (the round-6 quadratic
        finding).  A stop that leaks the lock merely disables
        compaction for this epoch: reads degrade to O(records) but
        stay exact, and the next epoch gets a fresh lock.
        """
        if not ledger.compaction_lock.acquire(blocking=False):
            return
        try:
            view = ledger.view
            records = ledger.records
            n = len(records)
            budget, tokens, steps, delta, _banked = _fold_suffix(
                records[view.fold_index : n], view, None
            )
            ledger.view = _LedgerView(
                budget,
                tokens,
                steps,
                n,
                view.seen.including(delta),
            )
        finally:
            ledger.compaction_lock.release()

    def reset_usage(self) -> None:
        """Reset the whole accounting state to zero in ONE atomic store.

        Swaps in a fresh ledger epoch with a single ``STORE_ATTR`` —
        atomic under both thread interleaving and asynchronously
        injected exceptions.  A writer that already loaded the OLD
        epoch appends its record there: the transaction linearizes
        BEFORE the reset and is discarded with the old epoch.  A writer
        that loads the ledger after the swap lands in the new epoch
        with its whole triple.  Either way every observable state is
        coherent — never a mix of pre- and post-reset dimensions, and
        never a torn triple.  A session bank retried across the swap
        counts exactly once: its duplicate record carries the same
        session key, and the old epoch's record is no longer summed.

        The swap is also the EPOCH BOUNDARY for adjustment sources
        that outlive a run: a daemon sub-task's spend is tagged with
        the epoch token (:meth:`_usage_epoch`) when the job starts and
        its fold commits into that exact object, so a prior epoch's
        late spend settles in the discarded ledger and is never banked
        into the new epoch (an explicit, documented undercount versus
        real provider spend — see ``kiss.server.task_update``).

        Also the coherent replacement for zeroing the three counter
        properties one by one (the server's ``_zero_usage_counters``),
        which could otherwise interleave with a racing attribution.
        """
        self._usage_ledger = _UsageLedger()

    def _begin_run_budget(self, max_budget: float | None) -> None:
        """Take the run's budget (USD); called by :meth:`_reset` at run start.

        ``ChatSorcarAgent`` keeps the budget instead when its ``run``
        made the call: that ``run`` takes the budget earlier, before the
        task's row exists, :meth:`set_max_budget` may have changed it
        since, and a second assignment here would undo the change.

        Args:
            max_budget: The run's ``max_budget`` argument; ``None`` is
                :data:`DEFAULT_MAX_BUDGET`.
        """
        self.max_budget = max_budget if max_budget is not None else DEFAULT_MAX_BUDGET

    def set_max_budget(self, max_budget: float) -> bool:
        """Make *max_budget* (USD) the budget of the task this agent is running.

        Called from another thread than the agent's while the task runs
        (the daemon's ``setTaskBudget`` command).  The budget is this one
        attribute and nothing copies it: the task's limit check
        (:meth:`_check_total_budget`), the ``Budget:`` line
        (:meth:`_budget_status`), the running session's own cap and the
        summarizer's (:class:`_SessionAgent`), the next session's
        allowance (:meth:`perform_task`) and a later sub-agent's share
        each read it when they need it.  So the change holds from the
        next limit check to the end of the task, whichever session is
        starting or running when it lands, and a budget below what the
        task has spent ends the task at that check as any exhausted
        budget does.

        Args:
            max_budget: The new budget, a positive finite number.

        Returns:
            Whether the budget was changed.  Always ``True`` here; a
            subclass that knows whether its task runs
            (``ChatSorcarAgent``) returns ``False`` when none does, and
            changes nothing.
        """
        self.max_budget = max_budget
        return True

    def _begin_run_usage_epoch(self) -> None:
        """Start the run's usage epoch; called by :meth:`_reset` at run start.

        ``SorcarAgent.run`` also calls it ahead of its setup, so a run
        that fails there does not report the previous run's usage.
        ``ChatSorcarAgent`` overrides this with a no-op because its
        ``run`` starts the epoch earlier, when the task row is
        allocated: from that moment a side channel may capture the
        epoch, and a second swap here would discard its spend.
        """
        self.reset_usage()

    def usage_snapshot(self) -> tuple[float, int, int]:
        """Return one coherent ``(budget_used, total_tokens_used, total_steps)``.

        Sums ONE ledger epoch (see :func:`_ledger_totals`), so the
        triple always describes a single prefix of the append-only
        history.  Reading the three properties separately instead can
        TEAR: each property read sums the ledger afresh, and a
        concurrent append or reset between two of those reads yields
        an impossible mix (e.g. the old budget with the new
        tokens/steps), which a final save would then keep.
        """
        return _ledger_totals(self._usage_ledger_object())

    def live_usage_snapshot(self) -> tuple[float, int, int]:
        """Return :meth:`usage_snapshot` plus the in-flight session's spend, counted once.

        A session's spend is folded into the ledger only when the
        session ends, so mid-session it is visible only on
        ``_current_executor``.  ``perform_task`` banks the session
        BEFORE dropping it from ``_current_executor``, so a reader
        here can observe both; the executor's triple is read first and
        then added only when the ledger prefix that produced the
        totals does not already contain the session
        (:func:`_ledger_totals_and_banked`), so every interleaving
        counts the session exactly once.  The ledger epoch is taken
        before the executor, and a session handed off or an epoch reset
        by :meth:`reset_usage` before the sums are added is detected by
        re-reading both afterwards: the read starts over, so the live
        triple is never added to a ledger it does not belong to.
        """
        while True:
            ledger = self._usage_ledger_object()
            executor = self._current_executor
            if executor is None:
                totals = _ledger_totals(ledger)
                if self._usage_ledger_object() is ledger:
                    return totals
                continue
            live_budget, live_tokens, live_steps = _session_usage(executor)
            budget, tokens, steps, banked = _ledger_totals_and_banked(
                ledger, _session_key(executor)
            )
            if self._usage_ledger_object() is not ledger:
                continue
            if banked:
                return budget, tokens, steps
            if self._current_executor is executor:
                return budget + live_budget, tokens + live_tokens, steps + live_steps

    def _attribute_usage(
        self,
        budget: float,
        tokens: int,
        steps: int,
        key: str | None = None,
        epoch: Any = None,
    ) -> None:
        """Add a usage delta to the cumulative counters as ONE record.

        The single atomic ``list.append`` keeps the three dimensions
        coherent (no reader can ever observe the budget grown but not
        the tokens) and cannot lose to or erase any other usage writer
        — including :meth:`_reset` (the record either lands in the old
        epoch, linearizing before the reset, or in the new one) and a
        server-thread fold.  Never blocks: there is no lock to leak.
        A zero delta appends nothing, so an empty classifier fold and
        repeated zero adjustments do not grow the ledger — and a
        keyed retry of a zero-delta transaction is symmetric (neither
        attempt appends).

        Args:
            budget: USD spend to add.
            tokens: Token count to add.
            steps: Step count to add.
            key: Stable transaction source for a RETRYABLE adjustment
                (a classifier fold, a keyed side-channel or side-call
                charge): a retry re-appends the same *key* and readers
                count it once.  ``None`` marks a one-shot adjustment
                (fan-out totals, TTS, property-setter deltas), which
                is appended at most once by its producer and therefore
                needs no dedup identity.
            epoch: The ledger epoch object captured at the start of
                the producer's transaction
                (:meth:`_usage_epoch`), or ``None`` for the current
                epoch.  Binding the commit to the captured object
                closes the check-then-commit race with a concurrent
                ``reset_usage()``: a commit for a superseded epoch
                lands in that discarded object instead of being
                misattributed to the new task's ledger.
        """
        if not budget and not tokens and not steps:
            return
        ledger = epoch if isinstance(epoch, _UsageLedger) else self._usage_ledger_object()
        self._commit_usage_event(
            ledger, _UsageEvent(key, float(budget), int(tokens), int(steps))
        )

    def _accumulate_usage(self, agent: Base) -> None:
        """Bank a finished sub-agent's budget, tokens and steps exactly once.

        Exactly-once per *agent* under BOTH asynchronous interruption
        and concurrency, with no lock and no compare-and-swap:

        * ``perform_task``'s session try block banks the executor on
          its success path and its ``except BaseException`` handler
          banks it again before re-raising, so a stop-injected
          ``KeyboardInterrupt`` (``PyThreadState_SetAsyncExc``,
          delivered at an arbitrary bytecode boundary) can land
          ANYWHERE inside the first call.  The commit is one atomic
          ``list.append`` of an immutable :class:`_UsageEvent`: an
          injection before the append leaves no trace (the retry banks
          the full amount once) and an injection after it can at worst
          make the retry append a DUPLICATE record with the SAME
          session key (:func:`_session_key` is retry-stable), which
          readers count once (:func:`_ledger_totals`).
        * A server-thread fold of a daemon sub-task's spend
          (``task_update``) racing the agent thread's bank of the same
          executor likewise
          appends at most one extra same-key record — deduplicated on
          read, so no interleaving double-counts or loses the spend.

        The pre-append ledger scan (the folded sources plus the
        unfolded suffix) is an optimization, not a correctness
        requirement: it keeps repeated banks of an already-banked
        session from growing the ledger.
        See ``test_conc2026_relentless_usage_double_bank.py``, which
        proves the exactly-once property by injecting at every opcode
        boundary and by racing concurrent bankers.

        The banked triple is read through :func:`_session_usage`, so a
        concurrent or interrupted response-accounting update on the
        executor can never hand this bank a torn source triple.
        """
        key = _session_key(agent)
        ledger = self._usage_ledger_object()
        if _ledger_totals_and_banked(ledger, key)[3]:
            return
        budget, tokens, steps = _session_usage(agent)
        self._commit_usage_event(ledger, _UsageEvent(key, budget, tokens, steps))

    def _live_budget_used(self) -> float:
        """The task's spend so far, including the live session's.

        ``self.budget_used`` holds the spend of prior sub-sessions plus
        any spend attributed mid-session by sub-agents
        (``_attribute_sub_usage``); the live executor's own spend is
        added on top because it is only folded into ``self.budget_used``
        when its session ends (:meth:`live_usage_snapshot` counts a
        session that is being banked at that moment once).

        Returns:
            Banked USD spend plus the in-flight session's.
        """
        return self.live_usage_snapshot()[0]

    def _budget_status(self) -> tuple[float, float]:
        """Return the task's ``(spent, max_budget)`` in USD.

        Installed as :attr:`KISSAgent.budget_status_hook` on every
        per-session executor, so the ``Budget:`` usage line the model
        sees reports the task's cumulative spend (earlier sessions and
        sub-agents included, :meth:`_live_budget_used`) against the
        task's cap, not the session's own spend against its remaining
        allowance.
        """
        return self._live_budget_used(), self.max_budget

    def _check_total_budget(self) -> None:
        """Raise :class:`KISSError` when the task's cumulative spend exceeds max_budget.

        Installed as :attr:`KISSAgent.budget_check_hook` on every
        per-session executor, so the executor's ``_check_limits`` also
        enforces the PARENT task's total budget
        (:meth:`_live_budget_used`).

        Raises:
            KISSError: If the cumulative spend exceeds ``self.max_budget``.
        """
        total = self._live_budget_used()
        if total >= self.max_budget:
            raise BudgetExceededError(
                f"Agent {self.name} budget exceeded (${total:.4f} / ${self.max_budget:.2f})."
            )

    def _system_prompt_task_settings(self) -> dict[str, str]:
        """Label → value pairs appended to the system prompt as "# Task Settings".

        Called once per task by :meth:`perform_task`, after ``_reset``
        resolved the run's model and budget, so the values describe the
        settings the task actually runs with, plus the host environment
        (unix user, IP address, OS, machine).  Subclasses extend the
        dict with the settings they know about (parallel mode, worktree
        mode, chat / task / parent ids, ...).

        Returns:
            Ordered mapping of setting labels to display values.
        """
        now = datetime.now(UTC)
        return {
            "Model name": self.model_name,
            "Max budget (USD)": f"${self.max_budget:.2f}",
            # Local and UTC of ONE clock read, so a run never spends a
            # turn on ``date`` and the two halves name the same instant.
            "Starting time": (
                now.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
                + " (" + now.strftime("%Y-%m-%d %H:%M:%S UTC") + ")"
            ),
            **_host_settings(),
        }

    def _continuation_state(self) -> str:
        """Return the state block of a continuation's first message (``""`` for a plain agent).

        A subclass that isolates the task (worktrees, files written)
        describes it here so a resumed session does not rediscover it.
        """
        return ""

    def _framework_instructions(self) -> str:
        """The framework's additions to the caller's system prompt.

        The user's ``AGENTS.md`` when it exists,
        :data:`IMPORTANT_INSTRUCTIONS` (the continuation contract, then
        the work dir and this process's PID) and the ``# Task Settings``
        section.  What a task shares with other tasks comes first, each
        part ending in a cache break: the caller's system prompt, which
        every user of the account sends, then the user's standing
        instructions with the continuation contract, then the per-task
        tail.  With the ``order`` cache lever off
        (``Config.cache_prompt_order``) ``AGENTS.md`` comes last, behind
        the one cache break, so every task writes it to the prompt cache
        again.  A ``plain_io`` run gets none of it.

        Returns:
            The text to append after the caller's system prompt.
        """
        manager = self.docker_manager
        if manager is None or self.work_dir in manager.volumes:
            work_dir_line = WORK_DIR_LINE.format(work_dir=self.work_dir)
        else:
            work_dir_line = CONTAINER_WORK_DIR_LINE.format(
                work_dir=manager.workdir or "the directory every command starts in",
            )
        if manager is not None:
            work_dir_line += container_limits_line(*manager.resource_limits())
        instructions = IMPORTANT_INSTRUCTIONS.format(
            work_dir_line=work_dir_line, current_pid=str(os.getpid()),
        )
        instructions += self._task_settings_section()
        user_instructions = ""
        # User-authored: a cp1252 byte from a Windows editor must not
        # abort every task before its first model call (the same
        # tolerance ``skills.parse_frontmatter`` gives SKILL.md).  A
        # ``/remember`` replacing the file at this instant must neither
        # abort the task nor leave it without the instructions (Windows
        # denies the open mid-rename and has no file under the name for
        # a moment): ``read_bytes_if_file`` waits that out, and reads a
        # file removed at this instant as the absent file it is.
        raw = read_bytes_if_file(config_module.agents_md_path())
        if raw is not None:
            text = raw.decode("utf-8", errors="replace")
            user_instructions = "\n" + text.replace("\r\n", "\n").replace("\r", "\n")
        if not config_module.DEFAULT_CONFIG.cache_prompt_order:
            return instructions + user_instructions
        return SYSTEM_CACHE_BREAK + user_instructions + instructions

    def _task_settings_section(self) -> str:
        """The "# Task Settings" system-prompt section for this run.

        Every value is collapsed to a single whitespace-normalized
        line, so host-derived strings (user name, hostname, ...)
        containing newlines cannot inject extra lines or headings into
        the system prompt.

        Returns:
            The formatted section.
        """
        lines = "".join(
            f"- {label}: {' '.join(str(value).split())}\n"
            for label, value in self._system_prompt_task_settings().items()
        )
        return TASK_SETTINGS_HEADER + lines

    def _executor_model_config(self) -> dict[str, Any]:
        """Return the model config for a sub-agent, carrying the work dir.

        A copy of :attr:`model_config` with ``work_dir`` defaulted to this
        agent's work directory.  ``work_dir`` is a framework-only config
        key: the CLI-backed models (``cc/*``, ``codex/*``) launch their
        subprocess with it as the cwd, and API adapters ignore it.
        Sorcar's ``set_model`` copies the live model's config on a
        switch, so the work dir survives mid-run model changes.

        Returns:
            dict: The per-executor model config.
        """
        config: dict[str, Any] = dict(self.model_config or {})
        config.setdefault("work_dir", self.work_dir)
        return config

    def perform_task(
        self,
        tools: list[Callable[..., Any]],
        attachments: list[Attachment] | None = None,
    ) -> str:
        """Execute the task with auto-continuation across multiple sub-sessions.

        Each sub-session is a fresh :class:`KISSAgent`; one that returns
        ``finish(is_continue=True, ...)`` hands its summary to the next.
        The ``IMPORTANT_INSTRUCTIONS`` suffix names the work dir when the
        tools can reach it: on the host, or in a container that bind-mounts
        it (every container kiss starts from an image does; see
        :data:`WORK_DIR_LINE`).

        Args:
            tools: List of callable tools available to the agent during execution.
            attachments: Optional file attachments (images, PDFs) for the initial prompt.

        Returns:
            YAML string with 'success' and 'summary' keys on successful completion.

        Raises:
            KISSError: If the task fails after exhausting all sub-sessions,
                or after :data:`MAX_ZERO_PROGRESS_SESSIONS` consecutive
                continuations that made no progress (no tool call other
                than ``finish``, or a summary identical to the previous
                session's).
        """
        logger.info(
            "Executing task: agent=%s model=%s max_steps=%d max_budget=$%.2f pid=%d task=%r",
            self.name,
            self.model_name,
            self.max_steps,
            self.max_budget,
            os.getpid(),
            user_context.log_text(self.task_description),
        )
        # A ``finish`` among *tools* (a SEA's, taking more arguments)
        # replaces the built-in one, in its first slot.
        own_finish = [tool for tool in tools if tool.__name__ == "finish"]
        all_tools = (own_finish or [finish]) + [tool for tool in tools if tool not in own_finish]

        progress_section = ""
        summaries: list[str] = []
        previous_summary: str | None = None  # the last continuation's, even if empty
        zero_progress_streak = 0
        system_prompt = self.system_prompt
        # Under ``plain_io`` the model reads the caller's system prompt
        # alone: the operational instructions, the Task Settings and the
        # user's AGENTS.md are the framework's own additions (see
        # :func:`kiss.core.models.model.plain_io`).
        if not plain_io(self.model_config):
            system_prompt += self._framework_instructions()
        for session in range(self.max_sub_sessions):
            # One coherent snapshot for the whole session prologue: a
            # server-thread fold can land between two separate
            # property reads and tear the triple (see usage_snapshot).
            budget_banked, tokens_banked, steps_banked = self.usage_snapshot()
            remaining_budget = self.max_budget - budget_banked
            if remaining_budget <= 0:
                exhausted = BudgetExceededError(
                    f"Agent {self.name} budget exhausted "
                    f"(${budget_banked:.4f} / ${self.max_budget:.2f})."
                )
                partial = self._budget_exhausted_result(None, summaries, exhausted)
                if partial is None:
                    raise exhausted
                return partial
            self._set_printer_offsets()
            logger.info(
                "Session %d start: agent=%s budget_remaining=$%.4f total_tokens=%d total_steps=%d",
                session,
                self.name,
                remaining_budget,
                tokens_banked,
                steps_banked,
            )
            executor = _SessionAgent(f"{self.name} Session-{session}", self, budget_banked)
            executor.pre_step_hook = self.pre_step_hook
            executor.tool_call_guard = self.tool_call_guard
            executor.helper_charge_hook = self.helper_charge_hook
            executor.late_helper_charge_hook = self.late_helper_charge_hook
            executor.context_reset_hook = self.context_reset_hook
            if session > 0 and self.context_reset_hook is not None:
                # A new session starts from an empty context: nothing
                # shown to the previous session's model is visible now.
                self.context_reset_hook()
            executor.budget_check_hook = self._check_total_budget
            executor.budget_status_hook = self._budget_status
            self._current_executor = executor
            # Every exit of the run, a stop-injected ``KeyboardInterrupt``
            # included, banks the session BEFORE dropping it from
            # ``_current_executor`` and before any recovery work: the
            # runner's terminal ``result`` event and the persisted
            # ``task_history`` row read these counters
            # (``_subtask_metrics``), and ``_summarize_failed_session``'s
            # budget math subtracts only ``self.budget_used``, which
            # must already include the failed session's spend.  A
            # server-thread reader summing "banked + live"
            # (``_live_agent_usage``) between the two statements sees
            # the session twice for a few bytecodes rather than not at
            # all, and a re-read of a banked session is exact
            # (``_accumulate_usage`` dedups by session key).
            try:
                try:
                    result = executor.run(
                        model_name=self.model_name,
                        prompt_template=TASK_PROMPT,
                        arguments={
                            "task_description": self.task_description,
                            "previous_progress": progress_section,
                        },
                        system_prompt=system_prompt,
                        tools=all_tools,
                        max_steps=self.max_steps,
                        max_budget=remaining_budget,
                        model_config=self._executor_model_config(),
                        printer=self.printer,
                        verbose=self.verbose,
                        attachments=attachments if session == 0 else None,
                        llm_call_hook=self.llm_call_hook,
                        tool_call_hook=self.tool_call_hook,
                        llm_response_hook=self.llm_response_hook,
                        compaction=self.compaction,
                    )
                finally:
                    _fold_helper_spend(executor)
                    self._accumulate_usage(executor)
                    self._current_executor = None
            except BudgetExceededError as exc:
                partial = self._budget_exhausted_result(executor, summaries, exc)
                if partial is None:
                    raise
                return partial
            except Exception as exc:
                logger.debug("Exception caught", exc_info=True)
                is_context_overflow = isinstance(exc, ContextWindowExceededError)
                if (
                    not is_context_overflow
                    and (exc.__cause__ is not None or not isinstance(exc, KISSError))
                ) or executor.step_count <= 1:
                    error_result = finish(False, False, f"{type(exc).__name__}: {exc}")
                    if not summaries:
                        # The executor raised before it could emit its own
                        # result.  Its session is banked, so the event
                        # carries the task's totals like a merged one: the
                        # session's own, added to offsets a child's fold
                        # may have re-published since, would count twice.
                        self._emit_merged_result_event(yaml.safe_load(error_result))
                        return error_result
                    # Terminal like any final-session finish: merged
                    # with the prior sessions' summaries below.
                    result = error_result
                else:
                    result = finish(
                        False,
                        True,
                        self._summarize_failed_session(executor, session, exc),
                    )
            except BaseException:
                # The stop can land inside the ``finally``'s own bank,
                # before its atomic append: bank the session again
                # (exact-once by session key) before the stop propagates.
                # Likewise the executor's helper fold (idempotent), which
                # a stop can interrupt in ``run``'s own ``finally``.
                _fold_helper_spend(executor)
                self._accumulate_usage(executor)
                self._current_executor = None
                raise

            try:
                payload = yaml.safe_load(result)
            except Exception:  # pragma: no cover
                logger.debug("Exception caught", exc_info=True)
                payload = {}
            if not isinstance(payload, dict):  # pragma: no cover
                payload = {}

            success = coerce_bool(payload.get("success", False))
            is_continue = coerce_bool(payload.get("is_continue", False))

            if not is_continue or success:
                if summaries:
                    payload["summary"] = _build_exhaustion_summary(
                        summaries,
                        f"<h3>Final Session</h3>\n{payload.get('summary', '') or '(no summary)'}",
                    )
                    result = yaml.dump(payload, sort_keys=False)
                    self._emit_merged_result_event(payload)
                return result

            summary = payload.get("summary", "")
            # Zero-progress guard: a continuation that called no tool but
            # ``finish``, or that repeated the previous session's summary
            # verbatim (an empty one included — ``summaries`` below keeps
            # only non-empty ones), did nothing the next session could
            # build on.
            stalled = executor.tool_calls_made == 0 or summary == previous_summary
            previous_summary = summary
            zero_progress_streak = zero_progress_streak + 1 if stalled else 0
            if summary:
                summaries.append(summary)
            if zero_progress_streak >= MAX_ZERO_PROGRESS_SESSIONS:
                self._fail_after_sessions(
                    summaries,
                    f"Task stopped after {zero_progress_streak} consecutive "
                    "sub-sessions with no progress (no tool calls or an "
                    "unchanged summary)",
                )
            # Rebuilt after every continuation, one with an empty summary
            # included: the state (a worktree merged since, the files
            # written since) and the number are the next session's own.
            progress_section = CONTINUATION_PROMPT.format(
                progress_text=_capped_progress_text(summaries),
                state_text=self._continuation_state(),
                continuation_number=session + 1,
            )
        self._fail_after_sessions(
            summaries,
            f"Task failed after {self.max_sub_sessions} sub-sessions",
        )

    def _fail_after_sessions(self, summaries: list[str], banner: str) -> NoReturn:
        """End the run with *banner* after its sub-sessions stopped paying off.

        Shared by the two ways :meth:`perform_task` gives up without a
        terminal ``finish``: every sub-session was used, or
        :data:`MAX_ZERO_PROGRESS_SESSIONS` continuations in a row made
        no progress.  Emits the merged ``result`` event (the prior
        sessions' summaries followed by *banner*, see
        :func:`_build_exhaustion_summary`) and raises a :class:`KISSError`
        flagged ``terminal_result_broadcast`` so the runner does not
        emit a second terminal event.

        Args:
            summaries: Prior sessions' summaries, oldest first.
            banner: The short reason shown as the terminal result.

        Raises:
            KISSError: Always, carrying *banner*.
        """
        self._emit_merged_result_event(
            {
                "success": False,
                "is_continue": False,
                "summary": _build_exhaustion_summary(summaries, banner),
            }
        )
        err = KISSError(banner)
        err.terminal_result_broadcast = True  # type: ignore[attr-defined]
        raise err

    def _budget_exhausted_result(
        self,
        executor: KISSAgent | None,
        summaries: list[str],
        exc: BudgetExceededError,
    ) -> str | None:
        """Turn a sub-agent's budget exhaustion into a partial result.

        A top-level task keeps raising *exc*: the server, the CLI and
        the result panel all report "budget exceeded" from it.  A
        sub-agent (a ``run_parallel`` child or a ``run_agent``
        dispatch, marked by ``_subagent_info``) instead returns a
        ``finish(success=False, is_continue=False, ...)`` result whose
        summary quotes what it did (:func:`_partial_result_html`),
        preceded by any prior sessions' summaries — so the parent can
        use the work instead of receiving a bare "Task failed".  The
        merged result event is emitted here because the executor
        raised before it could emit its own.

        Args:
            executor: The session that ran out of budget, or ``None``
                when the budget ran out between sessions.
            summaries: Prior sessions' summaries, oldest first.
            exc: The budget error.

        Returns:
            The partial result string for a sub-agent, ``None`` for a
            top-level task (the caller re-raises *exc*).
        """
        if getattr(self, "_subagent_info", None) is None:
            return None
        # Cumulative figures (the executor's spend is already banked,
        # and nested sub-agents' spend is attributed here, not to the
        # executor).
        budget_used, _tokens, total_steps = self.usage_snapshot()
        payload = {
            "success": False,
            "is_continue": False,
            "summary": _build_exhaustion_summary(
                summaries,
                _partial_result_html(
                    executor,
                    exc,
                    budget_used,
                    self.max_budget,
                    total_steps,
                ),
            ),
        }
        self._emit_merged_result_event(payload)
        result: str = yaml.dump(payload, sort_keys=False)
        return result

    def _set_printer_offsets(self) -> None:
        """Make the printer add this task's banked totals to every event.

        Each sub-session (and the failed-session summarizer) is a fresh
        :class:`KISSAgent` whose counters start at zero; the printer adds
        these offsets so the UI shows the task's cumulative usage.

        The totals are snapshotted under :data:`_OFFSET_PUBLISH_LOCK`,
        the lock a child's fold (``sorcar_agent._attribute_sub_usage``)
        publishes under from its own thread, so a fold landing between
        this method's snapshot and its publish can never be overwritten
        by the older, smaller snapshot.
        """
        if self.printer is None:
            return
        locked_call(_OFFSET_PUBLISH_LOCK, publish_usage_offsets, self, self.printer)

    def _summarize_failed_session(
        self,
        executor: KISSAgent,
        session: int,
        exc: Exception,
    ) -> str:
        """Summarize a failed sub-session's trajectory with one helper LLM call.

        Builds the scripted :func:`~kiss.agents.sorcar.handoff_digest.handoff_digest`
        of *executor*'s trajectory and asks a tool-less summarizer
        :class:`KISSAgent` (``finish`` only) to write from it the
        progress text the next sub-session continues from.  The
        summarizer's spend is folded into this agent's totals.  Since
        the summarizer gets no tool but ``finish``, restricted runs
        (``append_basic_tools=False``) use it too.

        Args:
            executor: The failed sub-session's executor agent.
            session: Index of the failed sub-session.
            exc: The exception that ended the sub-session.

        Returns:
            The summary text, or the plain ``"Agent failed: ..."``
            fallback when summarization itself fails.
        """
        try:
            digest = handoff_digest(executor.messages, self._files_written())
            # The caller (``perform_task``'s failure handler) banked
            # the failed executor's spend into ``self.budget_used``
            # before calling here, so the remaining budget is a plain
            # subtraction — subtracting ``executor.budget_used`` again
            # would double-count it.
            banked = self.budget_used
            summarizer_budget = max(0.01, self.max_budget - banked)
            # The summarizer prints through the task's printer, whose
            # offsets still exclude the failed session just banked; its
            # usage events would show the task's cost dropping by that
            # session's spend until the next session re-bases them.
            self._set_printer_offsets()
            summarizer_agent = _SessionAgent(f"{self.name} Summarizer", self, banked, 0.01)
            # The task's live session while it runs, like a session
            # executor: the task-wide budget check sees spend a
            # sub-agent attributes to the task meanwhile (not just the
            # allowance computed above) plus the summarizer's own, and
            # the live usage readers see the summarizer's spend.  Banked
            # exactly once (by its session key) on every exit, a stop
            # landing inside the ``finally``'s own bank included.
            summarizer_agent.budget_check_hook = self._check_total_budget
            summarizer_agent.budget_status_hook = self._budget_status
            self._current_executor = summarizer_agent
            try:
                try:
                    summarizer_result = summarizer_agent.run(
                        model_name=self.model_name,
                        prompt_template=SUMMARIZER_PROMPT,
                        tools=[SummarizerFinish.finish],
                        arguments={
                            "digest": digest,
                            "reason": f"session {session + 1}: {exc}",
                        },
                        max_steps=SUMMARIZER_MAX_STEPS,
                        max_budget=summarizer_budget,
                        model_config=self._executor_model_config(),
                        printer=self.printer,
                        verbose=self.verbose,
                        print_prompts=False,
                        compaction=self.compaction,
                    )
                finally:
                    self._accumulate_usage(summarizer_agent)
                    self._current_executor = None
            except BaseException:
                self._accumulate_usage(summarizer_agent)
                self._current_executor = None
                raise
            try:
                parsed = yaml.safe_load(summarizer_result)
                summary_text = (
                    parsed.get("summary", summarizer_result)
                    if isinstance(parsed, dict)
                    else summarizer_result
                )
            except Exception:  # pragma: no cover
                logger.debug("Exception caught", exc_info=True)
                summary_text = summarizer_result
        except Exception:  # pragma: no cover – requires summarizer LLM failure
            logger.debug("Exception caught", exc_info=True)
            summary_text = f"Agent failed: {exc}"
        return str(summary_text)

    def _files_written(self) -> set[Path]:
        """Return the files the task has written so far (``set()`` for a plain agent).

        A subclass that tracks its file tools (Sorcar) reports them here;
        the hand-off digest and the continuation message list them so a
        resumed session does not re-read what it wrote.
        """
        return set()

    def _emit_merged_result_event(self, payload: dict[str, Any]) -> None:
        """Emit a ``type="result"`` event with the task's cumulative totals.

        Complements — never replaces — the per-session Result events emitted
        by the inner :class:`KISSAgent`.  Called from :meth:`perform_task`
        only when the terminal outcome depends on information the inner
        emit could not carry:

        * prior session summaries must be preserved (multi-session merge),
        * all sub-sessions were exhausted (no inner session ever returned a
          terminal ``is_continue=False``), or
        * the session raised before it could emit a result of its own.

        For a single session that ends with ``finish``, the inner Result
        event is already authoritative and this helper is not called.

        The offsets are read and the event printed under
        :data:`_OFFSET_PUBLISH_LOCK`, which every publisher of new
        offsets (:func:`publish_usage_offsets`) also holds: the printer
        adds its CURRENT offsets back inside ``print``, so a fold on
        another thread moving them between this method's read and the
        printer's add would over-state the result.

        Args:
            payload: Dict with ``success``, ``is_continue`` and ``summary``
                keys.  Serialized to YAML as the event ``content``.
        """
        if self.printer is None:
            return
        locked_call(_OFFSET_PUBLISH_LOCK, self._print_merged_result, payload)

    def _print_merged_result(self, payload: dict[str, Any]) -> None:
        """Print the merged ``result`` event (``_OFFSET_PUBLISH_LOCK`` held)."""
        printer: Any = self.printer
        budget, tokens, steps = self._usage_net_of_printer_offsets()
        printer.print(
            yaml.dump(payload, sort_keys=False),
            type="result",
            step_count=steps,
            total_tokens=tokens,
            cost=f"${budget:.4f}",
            cost_usd=budget,
        )

    def _emit_usage_totals(self) -> None:
        """Emit a ``usage_info`` event carrying this task's cumulative totals.

        The run's last word on its spend: emitted at the end of
        ``SorcarAgent.run``, after every fold that can land past the
        last session's final event (a stopped or late ``run_agent``
        job's spend, the classifier's of a run that ended before
        ``_reset``), so the UI's cost matches the persisted task cost.

        The structured fields are the ledger's ABSOLUTE totals, sent
        through the printer's ``broadcast`` rather than ``print``: the
        latter adds its per-task offsets to session-relative values,
        and a fold on another thread moving those offsets between this
        method's read and the printer's add would overstate the event.
        A printer without ``broadcast`` (console) has no offsets and
        gets the same totals through ``print``.

        Snapshot and publication happen under
        :data:`~kiss.agents.sorcar.persistence.TASK_USAGE_LOCK`, which a
        sub-task's late charge holds across its own bank and
        publication, so the two publications cannot interleave and
        leave this older snapshot as the task's last word.
        """
        if self.printer is None:
            return
        from kiss.agents.sorcar.persistence import TASK_USAGE_LOCK

        locked_call(TASK_USAGE_LOCK, self._publish_usage_totals)

    def _publish_usage_totals(self) -> None:
        """Send the ledger's totals as one ``usage_info`` event (lock held)."""
        # One snapshot for both the text and the structured fields,
        # so a fold landing between two reads cannot make them
        # disagree.
        printer: Any = self.printer
        budget, tokens, steps = self.usage_snapshot()
        # No limits in the text: this runs in ``SorcarAgent.run``'s
        # ``finally``, also for a run that never reached ``_reset``.
        text = f"Steps: {steps}, Total tokens: {tokens:,}, Budget: ${budget:.4f}, "
        cost = f"${budget:.4f}"
        broadcast = getattr(printer, "broadcast", None)
        if callable(broadcast):
            broadcast(
                {
                    "type": "usage_info",
                    "text": text,
                    "total_tokens": tokens,
                    "cost": cost,
                    "cost_usd": budget,
                    "total_steps": steps,
                }
            )
            return
        printer.print(
            text,
            type="usage_info",
            total_tokens=tokens,
            cost=cost,
            cost_usd=budget,
            total_steps=steps,
        )

    def _usage_net_of_printer_offsets(self) -> tuple[float, int, int]:
        """Return this task's cumulative ``(budget, tokens, steps)`` minus the printer offsets.

        The printer adds its per-task offsets to every event's totals,
        but this agent's snapshot is already CUMULATIVE, so the raw
        values passed down are the snapshot MINUS the current offsets.
        The offsets are read, never mutated: an earlier design zeroed
        them around the print, and an asynchronously injected stop
        could skip the restoration (round-4 finding 5).  The caller
        holds :data:`_OFFSET_PUBLISH_LOCK`, so the three reads see one
        published generation.

        Returns:
            The net ``(budget, tokens, steps)`` triple.
        """
        tokens_offset = int(getattr(self.printer, "tokens_offset", 0) or 0)
        budget_offset = float(getattr(self.printer, "budget_offset", 0.0) or 0.0)
        steps_offset = int(getattr(self.printer, "steps_offset", 0) or 0)
        # One coherent triple (see usage_snapshot): three separate
        # property reads could tear across a concurrent bank.
        budget, tokens, steps = self.usage_snapshot()
        return budget - budget_offset, tokens - tokens_offset, steps - steps_offset

    def run(
        self,
        model_name: str | None = None,
        prompt_template: str = "",
        arguments: dict[str, str] | None = None,
        system_prompt: str = "",
        max_steps: int | None = None,
        max_budget: float | None = None,
        model_config: dict[str, Any] | None = None,
        work_dir: str | None = None,
        printer: Printer | None = None,
        max_sub_sessions: int | None = None,
        docker_image: str | None = None,
        verbose: bool | None = None,
        tools: list[Callable[..., Any]] | None = None,
        attachments: list[Attachment] | None = None,
        llm_call_hook: (Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None) = None,
        tool_call_hook: Callable[[str, dict[str, Any]], Verdict] | None = None,
        llm_response_hook: Callable[[LLMReply], Verdict] | None = None,
        compaction: bool = True,
    ) -> str:
        """Run the agent with the provided tools.

        Args:
            model_name: LLM model to use. Defaults to "claude-opus-4-6".
            prompt_template: Task prompt template with format placeholders.
            arguments: Dictionary of values to fill prompt_template placeholders.
            system_prompt: System-level instructions passed to the underlying LLM
                via model_config. Defaults to empty string (no system instructions).
            max_steps: Maximum steps per sub-session. Defaults to 10000.
            max_budget: Maximum budget in USD. Defaults to 200.0.
            model_config: Optional dictionary of additional model configuration
                parameters (e.g. temperature, top_p). Defaults to None.
            work_dir: Working directory for the agent. Defaults to a directory of
                this process's own in the agents' temp directory (:func:`resolve_work_dir`).
            printer: Printer instance for output display.
            max_sub_sessions: Maximum continuation sub-sessions. Defaults to 10000.
            docker_image: Docker image name to run tools inside a container.
            verbose: Whether to print output to console. Defaults to True.
            tools: List of callable tools available to the agent during execution.
            attachments: Optional file attachments (images, PDFs) for the initial prompt.
            llm_call_hook: Optional hook installed on every per-session
                executor :class:`KISSAgent` (see
                :meth:`kiss.core.kiss_agent.KISSAgent.run`): called before
                every LLM call with the new messages about to be sent, and
                its return value replaces them.  Defaults to None (no hook).
            tool_call_hook: Optional hook installed on every per-session
                executor :class:`KISSAgent` (see
                :meth:`kiss.core.kiss_agent.KISSAgent.run`): called before
                every tool call with the tool's name and arguments and
                returns a :class:`~kiss.core.tool_verdict.Verdict`:
                ``refuse(text)`` suppresses the call and the model reads
                *text* as the tool's result, ``ALLOW`` lets it run,
                ``end_run(result)`` ends the run with *result*.
                Defaults to None (no hook).
            llm_response_hook: Optional hook installed on every per-session
                executor :class:`KISSAgent` (see
                :meth:`kiss.core.kiss_agent.KISSAgent.run`): called after
                every model reply with an :class:`~kiss.core.llm_reply.LLMReply`
                (text, tool calls, token usage, model); ``ALLOW`` goes on,
                ``end_run(result)`` ends the run.  Defaults to None (no hook).
            compaction: Whether the run's sessions compact their context
                (see :meth:`kiss.core.kiss_agent.KISSAgent.run`): every
                per-session executor and the summarizer get it.  False
                never compacts; True (the default) compacts while the
                global Compaction setting is on.

        Returns:
            YAML string with 'success' and 'summary' keys.
        """
        self._reset(
            model_name,
            max_sub_sessions,
            max_steps,
            max_budget,
            work_dir,
            docker_image,
            printer,
            verbose,
            model_config,
        )
        self.system_prompt = system_prompt
        self.llm_call_hook = llm_call_hook
        self.tool_call_hook = tool_call_hook
        self.llm_response_hook = llm_response_hook
        self.compaction = compaction
        args = arguments or {}
        self.task_description = substitute_prompt_args(prompt_template, args)

        if self.docker_image:
            if guest.active():
                # A container, like an exec bridge, is started by the daemon
                # under the owner's account, outside any sandbox.
                raise guest.Refused(
                    "Docker mode and exec bridges are not available to a guest of this machine"
                )
            from kiss.agents.sorcar.docker_manager import DockerManager

            # The work dir is bind-mounted at its host path and is the
            # container's working directory, so relative paths and the
            # ``Work dir`` prompt line mean the same thing inside and out.
            # An attached ``container:<id>`` ignores both (see DockerManager).
            from kiss.agents.sorcar.exec_bridge import BRIDGE_PREFIX, ExecBridge

            # ``exec:<url>``: the tools run on a remote environment through
            # a local exec bridge instead of a Docker container (ExecBridge).
            manager_class: Any = (
                ExecBridge if self.docker_image.startswith(BRIDGE_PREFIX) else DockerManager
            )
            with manager_class(
                self.docker_image,
                workdir=self.work_dir,
                volumes={self.work_dir: self.work_dir},
            ) as docker_mgr:
                self.docker_manager = docker_mgr
                if self.printer:
                    _printer = self.printer

                    def _docker_stream(text: str) -> None:
                        _printer.print(text, type="bash_stream")

                    docker_mgr.stream_callback = _docker_stream
                try:
                    return self.perform_task(tools or [], attachments=attachments)
                finally:
                    self.docker_manager = None
        return self.perform_task(tools or [], attachments=attachments)
