# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Backend server for the Sorcar agent (``AgentServer``).

The per-command handlers, task-runner, worktree flow and
autocomplete logic live in sibling mixin modules.  This file keeps the
per-tab state accessors, the command dispatcher, and the history /
chat / commit-message helpers.

``AgentServer`` is consumed by :class:`RemoteAccessServer`
(:mod:`kiss.server.web_server`), which owns the actual I/O transport
(one WSS endpoint: token-authenticated for local Python clients,
password-authenticated for remote browsers) and instantiates a
:class:`WebPrinter` whose ``broadcast`` method fans events out to
every connected client.  No stdin/stdout transport remains: the old
per-tab subprocess model has been fully replaced by the single
``kiss-web`` daemon.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import queue
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, cast

from kiss.agents.sorcar import history_archive, sea_commands
from kiss.agents.sorcar import persistence as _persistence
from kiss.agents.sorcar.event_text import serialised
from kiss.agents.sorcar.machines import (
    HISTORY_MAX_PAGE,
    HISTORY_PAGE,
    LOCAL_MACHINE,
    HistoryPage,
    Machine,
    MachineError,
    fetch_history,
    label_synced_rows,
    load_machines,
    local_machine_name,
    machine_label,
    merged_history,
)
from kiss.agents.sorcar.persistence import (
    _EVERY_ROW,
    TASK_USAGE_LOCK,
    _backfill_task_machines,
    _chat_first_tasks,
    _chat_summaries,
    _chat_task_tree,
    _flush_chat_events,
    _get_adjacent_task_by_chat_id,
    _history_date_range,
    _history_work_dirs,
    _is_failed_result,
    _load_chat_events_by_task_id,
    _load_default_model,
    _load_history,
    _load_input_texts,
    _load_latest_chat_events_by_chat_id,
    _load_model_usage,
    _load_subagent_rows_by_parent_task_id,
    _load_task_events_by_seq,
    _recover_orphaned_tasks,
    _structured_usage_totals,
    _task_events_stamp,
    task_end_ms,
    usage_totals_event,
)
from kiss.agents.sorcar.projects import HISTORY_PROJECT_PAGE
from kiss.agents.sorcar.sorcar_agent import _subagent_done_event
from kiss.core.locked import _race_delay, locked_call
from kiss.core.models.model_info import (
    _guests_registry,
    get_default_model,
    get_model_prices,
    is_known_model,
    list_custom_models,
)
from kiss.core.utils import is_root_dir
from kiss.server import (
    access,
    agent_state,
    heap_keeper,
    lazy_replay,
    machine_load,
    office_ai,
    user_store,
)
from kiss.server.agent_state import AgentState
from kiss.server.autocomplete import (
    _AutocompleteMixin,
    ranked_function_calling_models,
)
from kiss.server.browser_tab import BrowserTabService
from kiss.server.commands import _CommandsMixin
from kiss.server.file_index import FileIndexRegistry
from kiss.server.helpers import model_vendor
from kiss.server.json_printer import (
    _DISPLAY_EVENT_TYPES,
    JsonPrinter,
    _coalesce_events,
    task_metrics_from_session,
    with_synthesized_events,
)
from kiss.server.merge_flow import _MergeFlowMixin
from kiss.server.pr_flow import _PrFlowMixin
from kiss.server.tab_registry import TabRegistry, address_of
from kiss.server.task_runner import (
    _rows_of_run,
    _run_goes_on,
    _run_key,
    _run_keys,
    _TaskRunnerMixin,
)
from kiss.server.task_update import (
    TaskUpdateRunner,
    mark_legacy_updates_as_side_channels,
    start_remote_usage_sync,
)
from kiss.server.terminal_tab import TerminalService

__all__ = ["AgentServer"]

logger = logging.getLogger(__name__)

_OWN_ROW_MARKS: dict[str, Any] = {
    "owner": "", "access": access.OWNER, "shared_by": "", "shared_with": 0,
}
"""What ``access.row_marks`` says of a row of the machine owner's that nobody shares."""


def _access_marks(tab_access: tuple[str, str]) -> dict[str, str]:
    """Return the two fields a frame of a tab says its user's access with.

    Args:
        tab_access: What ``access.tab_access`` returned: the mode
            (``owner``, ``full`` or ``read``) and who shared.

    Returns:
        ``{"access", "sharedBy"}``, which the page reads from every
        ``task_events`` frame and from the ``status`` frames.
    """
    return {"access": tab_access[0], "sharedBy": tab_access[1]}


_REPLAY_STRIPPED_EXTRA_KEYS = (
    "model",
    "is_parallel",
)


def _extra_for_replay(extra: object) -> str:
    """Return *extra* with global-setting keys stripped for replay.

    See :data:`_REPLAY_STRIPPED_EXTRA_KEYS` for the rationale.  Non-
    string inputs and non-dict-JSON payloads are converted to ``""``
    (the persistence layer always writes a JSON object; any other
    shape is defensive coverage against a future spread / Object.assign
    reader smuggling arbitrary keys through).  An unparseable string
    is returned as-is — the frontend's ``JSON.parse`` is wrapped in
    ``try/catch`` and ignores the payload safely.

    Args:
        extra: The persisted ``extra`` value from
            ``_load_chat_events_by_task_id`` /
            ``_load_latest_chat_events_by_chat_id``.

    Returns:
        A JSON string with the stripped keys removed (or the original
        string if no stripped key was present and it parses as a
        dict), the original string when it does not parse as JSON,
        or ``""`` when *extra* is missing, not a string, or parses
        to a non-dict value.
    """
    if not isinstance(extra, str) or not extra:
        return ""
    try:
        parsed = json.loads(extra)
    except (json.JSONDecodeError, TypeError):
        return extra
    if not isinstance(parsed, dict):
        return ""
    if not any(key in parsed for key in _REPLAY_STRIPPED_EXTRA_KEYS):
        return extra
    return json.dumps(
        {key: value for key, value in parsed.items() if key not in _REPLAY_STRIPPED_EXTRA_KEYS}
    )


def _extra_dict(extra: object) -> dict[str, Any]:
    """Parse a task row's ``extra`` JSON into a dict.

    Args:
        extra: The persisted ``extra`` value (a JSON string), an
            already parsed dict, or anything else.

    Returns:
        The parsed object (or *extra* itself when it already is a
        dict); ``{}`` when *extra* is missing, not a string, not JSON,
        or not a JSON object.
    """
    if isinstance(extra, dict):
        return extra
    if not isinstance(extra, str) or not extra:
        return {}
    try:
        parsed = json.loads(extra)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _start_ts_from_extra(extra: object) -> int:
    """Return the ``startTs`` (ms since the epoch) persisted in *extra*.

    A task row's ``extra`` JSON carries the run's wall-clock start
    (stamped by ``ChatSorcarAgent.run`` when it allocated the row, or
    by the task runner's own start for a daemon-run task).  A history
    row carries it, and the timer of a viewer that attaches to a
    running sub-agent counts from it.

    Args:
        extra: The persisted ``extra`` value (a JSON string), or an
            already parsed dict.

    Returns:
        The start stamp, or ``0`` when *extra* has none or is
        malformed.
    """
    try:
        start_ts = int(_extra_dict(extra).get("startTs", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(start_ts, 0)


def _coerce_id(value: object) -> str | None:
    """Coerce a DB row id that may be a str or a legacy int to a string.

    Accepts legacy int ids from databases that escaped the UUID
    auto-migration (r3-vscode-H2 / r4-vscode-H1/H2) and stringifies
    them so the rest of the pipeline works uniformly with string ids.

    Args:
        value: The raw id value read from a DB row or persisted JSON.

    Returns:
        The non-empty string id, or ``None`` when *value* is missing,
        empty, zero, a bool, or of any other type.
    """
    if isinstance(value, str) and value:
        return value
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value:
        return str(value)
    return None


def _safe_seconds(value: object) -> float:
    """Return a persisted ``timestamp`` in epoch seconds, ``0.0`` for a corrupt one.

    SQLite's dynamic typing lets the non-STRICT ``REAL NOT NULL``
    timestamp column hold TEXT, BLOB or non-finite floats in hand-edited
    or third-party-corrupted rows.  Sent as read, bytes cannot be
    serialized and an infinite float is written as ``Infinity``, which
    the page's ``JSON.parse`` rejects: either loses the entire history
    response over a single row.

    Args:
        value: The raw ``timestamp`` value read from a history row.
    """
    try:
        seconds = float(value or 0)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return seconds if math.isfinite(seconds) else 0.0


def _safe_start_ms(value: object) -> int:
    """Convert a persisted ``timestamp`` (seconds) to epoch milliseconds.

    Args:
        value: The raw ``timestamp`` value read from a history row.

    Returns:
        Epoch milliseconds as an ``int``, or ``0`` when *value* is
        missing, non-numeric, or non-finite (:func:`_safe_seconds`).
    """
    try:
        return int(_safe_seconds(value) * 1000)
    except OverflowError:  # a finite float too large to scale
        return 0


def _is_embedded_image(im: object) -> bool:
    """Whether *im* (an ``images`` entry) carries a picture's base64 payload."""
    return isinstance(im, dict) and isinstance(im.get("b64"), str) and bool(im["b64"])


def _event_images(ev: object) -> list[dict[str, Any]]:
    """The pictures embedded in event *ev* (``images`` entries with a base64 payload), in order."""
    images = ev.get("images") if isinstance(ev, dict) else None
    if not isinstance(images, list):
        return []
    return [im for im in images if _is_embedded_image(im)]


def _lazy_replay_images(evs: list[dict[str, Any]], task_id: str) -> list[dict[str, Any]]:
    """Return *evs* with every embedded picture replaced by a handle fetched on demand.

    A ``tool_result``'s ``images`` carry base64 PNGs (a screenshot, a
    plot: ``JsonPrinter._collect_result_images``) and a sent message's
    the pictures it was sent with (``JsonPrinter.sent_file_previews``),
    which are most of a replayed transcript's bytes on the wire since
    base64 does not compress, while the page shows them only when their
    panel is open and scrolled to.  Each picture keeps its ``mime`` and
    ``path`` and loses its ``b64`` for ``lazy: {taskId, index}``, *index* being
    its ordinal among the pictures of the whole transcript in event
    order; ``media/main.js`` asks for the picture (``getReplayImage``)
    when it comes into view and :func:`_replay_image` finds it by the
    same count.  Events with pictures are copied, never changed in
    place: a running task's replay reads the printer's live recording,
    whose dicts are the ones later replays and fetches read.

    Args:
        evs: The transcript's events, in order.
        task_id: The task the transcript belongs to.
    """
    out: list[dict[str, Any]] = []
    index = 0
    for ev in evs:
        if "images" in ev:  # one event in hundreds: the others are not looked into
            out.append(_lazy_event_images(ev, task_id, index))
            index += len(_event_images(ev))
        else:
            out.append(ev)
    return out


def _lazy_event_images(ev: dict[str, Any], task_id: str, index: int) -> dict[str, Any]:
    """Return *ev* with its embedded pictures replaced by handles numbered from *index*."""
    if not _event_images(ev):
        return ev
    images: list[Any] = []
    for im in ev["images"]:
        if _is_embedded_image(im):
            images.append(
                {k: v for k, v in im.items() if k != "b64"}
                | {"lazy": {"taskId": task_id, "index": index}}
            )
            index += 1
        else:
            images.append(im)
    return {**ev, "images": images}


def _replay_image(events: object, index: int) -> dict[str, Any] | None:
    """The *index*-th embedded picture of *events*, as :func:`_lazy_replay_images` counts them.

    Args:
        events: The transcript's events (the persisted rows or the
            printer's live recording), in order.
        index: The picture's ordinal in the transcript.

    Returns:
        The picture's ``images`` entry (``b64``, ``mime``, ``path``), or
        ``None`` when the transcript has no such picture.
    """
    if not isinstance(events, list) or index < 0:
        return None
    seen = 0
    for ev in events:
        for im in _event_images(ev):
            if seen == index:
                return im
            seen += 1
    return None


def _coalesced_replay_events(events: object, task_id: str = "") -> list[dict[str, Any]]:
    """Coalesce a persisted event list for a replay broadcast.

    Persisted streams store one row per streamed token; merging
    consecutive same-type delta events (``thinking_delta`` /
    ``text_delta`` / ``system_output``) before broadcasting shrinks the
    ``task_events`` / ``adjacent_task_events`` payload and the
    frontend's replay loop by orders of magnitude while rendering
    identically.  With a *task_id*, the embedded pictures are replaced
    by handles the client fetches on demand
    (:func:`_lazy_replay_images`), before the frame budget is measured.

    Args:
        events: The ``events`` value loaded from persistence (typed
            ``object`` by the loaders; always a list of event dicts).
        task_id: The task the events belong to; empty keeps the
            pictures embedded.

    Returns:
        The coalesced event list.  Empty when *events* is not a list.
    """
    if not isinstance(events, list):
        return []
    evs = cast("list[dict[str, Any]]", events)
    if task_id:
        evs = _lazy_replay_images(evs, task_id)
    # Stamped once merged: of the deltas that one event replaces, it
    # has the fields of the first alone, and a transcript streamed
    # token by token has many times the events it replays as.
    evs = _coalesce_events(evs)
    for ev in evs:
        _stamp_replay_event(ev)
    return _bound_replay_events(evs)


def _stamp_replay_event(ev: dict[str, Any]) -> None:
    """Give a stored event its ``ts`` from its row's ``_timestamp``, in place."""
    legacy = ev.get("_timestamp")
    if isinstance(legacy, (int, float)) and math.isfinite(legacy):
        if "ts" not in ev and 0 < legacy <= 8.64e12:
            ev["ts"] = int(legacy * 1000)
    elif "_timestamp" in ev:
        # Junk from the dynamically typed SQLite column: bytes are
        # not JSON-serializable and a non-finite float is written as
        # ``Infinity``/``NaN``, which the page's ``JSON.parse``
        # rejects, so the key must not reach the frame sizing or
        # the transport.
        del ev["_timestamp"]


def _lazy_piece_events(
    source: lazy_replay.Recorded | lazy_replay.Stored,
    piece: lazy_replay.Piece,
    task_id: str,
    upto: int | None = None,
) -> list[dict[str, Any]]:
    """The events of *piece* of a lazily loaded transcript, as a replay sends them.

    Only the piece's events are read from *source*.  Each is prepared
    as :func:`_coalesced_replay_events` prepares a whole transcript's:
    its pictures become handles numbered over the whole transcript, a
    ``summary`` call that folded panels names them (``lazy: {taskId,
    seg}``, what the page asks ``getTaskEvents`` for), and streamed
    deltas are merged, but only where they are neighbours in the
    transcript, so a piece shows the panels the whole replay shows.

    A ``lazy_gone`` of a compact outline names the messages typed into
    the task among the panels it stands for by the position their text
    is read at (:meth:`lazy_replay.Plan._piece`); it is sent the
    :data:`_STEER_FIELDS` of those events instead.

    Args:
        source: Where the transcript's events are read from.
        piece: The piece to send (a method of the source's ``plan``
            returns it).
        task_id: The task the handles name.
        upto: The ``upto`` of the handle *piece* was asked for with,
            which the handles of its ``summary`` calls then name too:
            the panels opened inside it are read from that transcript.
    """
    handle: dict[str, Any] = {"taskId": task_id}
    if upto is not None:
        handle["upto"] = upto
    plan = source.plan
    steers = [
        at for item in piece if isinstance(item, dict) and item["type"] == "lazy_gone"
        for at in item["steers"]
    ]
    loaded = source.load(sorted({item for item in piece if isinstance(item, int)}.union(steers)))
    pictures = plan.pictures_before()
    out: list[dict[str, Any]] = []
    run: list[dict[str, Any]] = []
    previous = -2
    for item in piece:
        if not isinstance(item, int) or item != previous + 1:
            out += _coalesce_events(run)
            run = []
        if isinstance(item, dict) and item["type"] == "lazy_gone":
            typed = [_steer_fields(loaded.get(at, {})) for at in item["steers"]]
            out.append({**item, "steers": typed})
            previous = -2
        elif not isinstance(item, int):
            out.append(item)
            previous = -2
        elif item in loaded:  # not deleted since the scan
            ev = _lazy_event_images(loaded[item], task_id, pictures[item])
            if item in plan.summaries:
                ev = {**ev, "lazy": {**handle, "seg": plan.summaries[item]}}
            _stamp_replay_event(ev)
            run.append(ev)
            previous = item
    return _bound_replay_events(out + _coalesce_events(run))


#: What the page reads of a message typed into a task (``settleLostPrompt`` in main.js).
_STEER_FIELDS = ("type", "steer", "text", "promptIds")


def _steer_fields(ev: dict[str, Any]) -> dict[str, Any]:
    """The :data:`_STEER_FIELDS` of *ev*, the event a typed message's text is read from."""
    return {key: ev[key] for key in _STEER_FIELDS if key in ev}


def _first_piece_events(task_id: str, kept: dict[str, Any]) -> list[dict[str, Any]]:
    """The events of a stored task's first piece *kept*, as a replay sends them.

    Only the rows the piece names are read (``lazy_replay.first_piece``).
    Each is prepared as :func:`_lazy_piece_events` prepares it, and the
    ``trajectory`` stub is told what the user typed into the task
    (``steers``: the :data:`_STEER_FIELDS` of those messages).  A row
    deleted since the piece was kept is left out.

    Args:
        task_id: The task the handles name.
        kept: The piece and the messages, by the ``seq`` of their rows.
    """
    rows = {item[0] for item in kept["piece"] if isinstance(item, list)}
    by_seq = _load_task_events_by_seq(
        task_id, [(seq, seq) for seq in sorted(rows.union(kept["steers"]))],
    )
    steers = [_steer_fields(by_seq[seq]) for seq in kept["steers"] if seq in by_seq]
    out: list[dict[str, Any]] = []
    for item in kept["piece"]:
        if isinstance(item, list):
            if item[0] in by_seq:
                ev = _lazy_event_images(by_seq[item[0]], task_id, item[1])
                _stamp_replay_event(ev)
                out.append(ev)
        elif steers and item["type"] == "trajectory":
            out.append({**item, "steers": steers})
        else:
            out.append(item)
    return _bound_replay_events(out)


def _replay_events(
    session: dict[str, Any],
    events: object,
    task_id: str,
    lazy: bool = False,
    live: bool = False,
    compact: bool = False,
) -> list[dict[str, Any]]:
    """The events a replay of *session* sends for its transcript *events*.

    All of them, or with *lazy* only the piece the page shows first
    (:mod:`kiss.server.lazy_replay`): the outline of a running task, the
    results of a finished one beside its Trajectory stub.

    Args:
        session: The loader session the row-derived events come from
            (:func:`with_synthesized_events`).
        events: The transcript read so far: the row's events, or a
            running task's recording.  Not read for a lazy replay of
            a task that is not running: its first piece is read where
            the database keeps it.
        task_id: The task the picture and piece handles name.
        lazy: Send the first piece only.
        live: The task is running.
        compact: The page shows a running task in compact mode: its
            outline leaves out the panels compact mode's Trajectory
            line stands for, and a ``lazy_gone`` says where each
            was made (:func:`lazy_replay.plan_transcript`).
    """
    if not (lazy and task_id):
        return with_synthesized_events(_coalesced_replay_events(events, task_id), session)
    if live:
        source = lazy_replay.transcript(
            task_id, events if isinstance(events, list) else [], compact=compact,
        )
        shown = _lazy_piece_events(source, source.plan.outline(live=True), task_id)
    else:
        shown = _first_piece_events(task_id, lazy_replay.first_piece(task_id))
    return with_synthesized_events(shown, session)


# The transcript loads that hold the cyclic collector off, and whether
# it was on when the first of them began (:func:`_collector_paused`).
# Both change under ``heap_keeper.collector_switch``.
_collector_pauses = 0
_collector_was_on = False


@contextmanager
def _collector_paused() -> Iterator[None]:
    """Keep the cyclic garbage collector off while a stored transcript is read and prepared.

    A long transcript is tens of thousands of rows, each decoded into
    an event while the rows are still held.  The collector counted
    them as survivors and walked them, generation after generation, up
    to a full collection of everything the process holds: 100 ms and
    more in a daemon, in the middle of about one replay in three.
    None of it is garbage; the rows and the events are freed by their
    reference counts.

    The switch is the process's, so loads that overlap are counted:
    the collector comes back when the last of them ends, if it was on
    when the first began.  What other threads make meanwhile waits
    that long for its next collection, which is why this holds for the
    read of one transcript and not for anything open-ended (the scan
    of a file index does without it).

    When the collector comes back it would walk the transcript all the
    same: everything made meanwhile is young, and the events live
    until the replay is sent, through a young, a middle and a full
    collection (8 to 40 ms each for a long chat).  In a daemon, whose
    :class:`~kiss.server.heap_keeper.HeapKeeper` sweeps the frozen
    heap, they are frozen first: their reference counts free them.
    The freeze takes everything the process holds, so garbage that
    waits for its collection when the read begins would be frozen with
    the transcript and wait for a sweep (two thirds of what a daemon
    froze dead in a measurement).  The daemon collects it before the
    read: a full collection of the little its keeper leaves unfrozen,
    1 to 2 ms.  The keeper sweeps under the lock the switch is turned
    under, so a pause begins after a sweep, never in one.
    """
    global _collector_pauses, _collector_was_on
    with heap_keeper.collector_switch:
        if not _collector_pauses:
            _collector_was_on = gc.isenabled()
            if _collector_was_on and heap_keeper.installed() is not None:
                gc.collect()
            gc.disable()
        _collector_pauses += 1
    try:
        yield
    finally:
        with heap_keeper.collector_switch:
            _collector_pauses -= 1
            if not _collector_pauses and _collector_was_on:
                keeper = heap_keeper.installed()
                try:
                    if keeper is not None:
                        keeper.freeze()
                finally:
                    gc.enable()


def _stored_replay_events(
    session: dict[str, Any], lazy: bool, live: bool, no_row: bool = False,
) -> list[dict[str, Any]]:
    """The events a replay of *session* sends when its run has recorded none: the stored ones.

    Read from the database as it is now, so the caller decides what
    the transcript holds by where it calls this (see
    :meth:`AgentServer._enter_replay_cut`).  The events still queued
    for the transcript are written first: a tab was sent an event when
    it was queued, and a transcript read while the writer was behind
    replaced it with one that lacked it.  (A piece of a transcript
    loaded in pieces is read the same way, :mod:`kiss.server.lazy_replay`.)
    The read and what is made of it run with the cyclic collector off
    (:func:`_collector_paused`).

    Args:
        session: The row the replay names, read without its events.
        lazy: Send the first piece only (:func:`_replay_events`).
        live: The tab is attached to a run.
        no_row: *session* stands for a run without a row: nothing is stored.
    """
    task_id = str(session.get("task_id") or "")
    if lazy or no_row:
        return _replay_events(session, [], task_id, lazy, live)
    _flush_chat_events(task_id)
    with _collector_paused():
        stored = _load_chat_events_by_task_id(task_id)
        return _replay_events(session, stored["events"] if stored else [], task_id, lazy, live)


def _task_row(task_id: str) -> dict[str, Any]:
    """The row of *task_id* without its events; ``{}`` when it has none."""
    return (_load_chat_events_by_task_id(task_id, with_events=False) if task_id else None) or {}


def _ending_with_row_totals(
    events: list[dict[str, Any]], row: dict[str, Any],
) -> list[dict[str, Any]]:
    """*events*, a replay of what a run recorded, ending with its *row*'s totals once it is over.

    A late charge of a finished row
    (:func:`kiss.server.task_update.charge_side_channel_usage`)
    updates the row, sends its new totals to the row's tabs and writes
    them to the stored transcript: no recording holds them, and a
    replay of the recording sent after one put its tab back on the
    totals the run ended with.  The row's are added when its cost, its
    tokens or its steps are past the last ones *events* show (zeros
    when they show none: a run that spent nothing records none); a
    charge of a free model adds tokens and steps at no cost.  *row* is
    the row of the task *events* were recorded under, read in the hold
    of ``TASK_USAGE_LOCK`` in which the replay's place in the send
    queues is taken (:func:`_task_row`), the lock a charge holds from
    its row update to its send: the totals sent before that place are
    in it, and no later ones.  (Read behind that place, the row held a
    charge whose own totals a waiting older one then replaced.)

    Args:
        events: The events of the replay.
        row: The run's row, or ``{}`` when it has none.
    """
    spent = task_metrics_from_session(row)
    if spent is None or spent["end_ts"] <= 0:
        return events
    shown = _structured_usage_totals(
        next((ev for ev in reversed(events) if ev.get("type") == "usage_info"), {}),
    )
    if not (
        spent["cost"] > shown.get("cost", 0.0) + 1e-9
        or spent["tokens"] > shown.get("tokens", 0)
        or spent["steps"] > shown.get("steps", 0)
    ):
        return events
    totals = usage_totals_event(
        str(row["task_id"]), spent["tokens"], spent["cost"], spent["steps"],
    )
    return [*events, totals]


#: A replayed delta event's ``text`` is cut to this many characters
#: (head and tail kept).  Coalescing merges a legacy transcript's
#: uncapped bash chunks into one event, so the per-row cap of the
#: persistence loader is not enough on its own.
MAX_REPLAY_EVENT_TEXT_CHARS = 200_000
#: Budget, in serialized bytes, for the events of one replay frame.
#: A client drops its socket above 64 MiB (``_MAX_LINE_BYTES``) and a
#: laptop on a tunnel must not pull hundreds of megabytes per
#: reconnect; beyond the budget the
#: oldest events are left out and a note says so.
MAX_REPLAY_FRAME_BYTES = 16 * 1024 * 1024
_REPLAY_DELTA_TYPES = frozenset({"thinking_delta", "text_delta", "system_output"})
#: The events of a transcript a ``daemon_client`` run folds into its
#: outcome (``_Observed.absorb``): the task's settings, spend and result.
_RECOVERY_EVENT_TYPES = frozenset({"task_settings", "usage_info", "result"})
#: A CHATS row's ``title`` (its task text) is cut to this many
#: characters (head and tail kept; ``chat_first_task`` comes from its
#: loader already cut to 1000).  The sidebar shows three lines of it,
#: the tooltip and the tab's own task panel the rest; the whole prompt
#: is in the transcript's ``prompt`` event once the task is opened.
#: Uncut, one pasted prompt of 100 KB made every page of 50 rows
#: (re-sent on each task start and finish) a long wait on a slow
#: network; nine rows in ten are under 300 characters.
HISTORY_TITLE_CHARS = 2_000


def _clip_text(text: str, limit: int, where: str = "replay") -> str:
    """Return *text* cut to *limit* characters keeping its head and tail.

    Args:
        text: The text to cut.
        limit: The characters to keep, half from each end.
        where: What the cut text is part of, named in the note that
            replaces the omitted middle.
    """
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - 2 * half
    return text[:half] + f"\n... [{omitted} characters omitted from {where}] ...\n" + text[-half:]


def _bound_replay_events(evs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fit a coalesced replay under the per-event and per-frame caps.

    Clips every delta event's ``text`` to
    :data:`MAX_REPLAY_EVENT_TEXT_CHARS`, then walks the list from the
    newest event back and keeps only the suffix that fits in
    :data:`MAX_REPLAY_FRAME_BYTES` serialized; a ``system_output``
    note replaces the omitted prefix so the reader knows the
    transcript is cut.  The newest event is always kept (a ``result``
    larger than the whole budget still reaches the client rather than
    leaving the transcript empty).

    An event is measured as the transport sends it, on the text
    ``json.dumps`` writes for it, not on character counts: the default
    encoder escapes every non-ASCII character to ``\\uXXXX``, so a
    transcript of CJK text or emoji is three to six times its
    character count on the wire.  The text is megabytes for a long
    transcript, so it is written once: each event measured is
    replaced by a copy that holds its text
    (:func:`~kiss.agents.sorcar.event_text.serialised`), which the
    frame is then put together from.  A long stored row holds the
    text it was read from and is not written at all
    (``persistence._decode_event_row``).

    Args:
        evs: Coalesced events, oldest first (the entries measured are
            replaced in this list, the events themselves are not
            changed).

    Returns:
        The bounded event list.
    """
    total = 0
    kept_from = 0
    for i in range(len(evs) - 1, -1, -1):
        ev = evs[i]
        text = ev.get("text")
        if (
            isinstance(text, str)
            and len(text) > MAX_REPLAY_EVENT_TEXT_CHARS
            and ev.get("type") in _REPLAY_DELTA_TYPES
        ):
            # Copied, not edited in place: an un-merged event may be
            # the printer's live recording entry.
            ev = {**ev, "text": _clip_text(text, MAX_REPLAY_EVENT_TEXT_CHARS)}
        measured = evs[i] = serialised(ev)
        total += len(measured.text)
        if total > MAX_REPLAY_FRAME_BYTES and i < len(evs) - 1:
            kept_from = i + 1
            break
    if kept_from == 0:
        return evs
    kept = evs[kept_from:]
    note: dict[str, Any] = {
        "type": "system_output",
        "text": (
            f"[{kept_from} earlier events are not shown: the transcript "
            f"exceeds the {MAX_REPLAY_FRAME_BYTES >> 20} MB replay limit]"
        ),
    }
    if kept and "ts" in kept[0]:
        note["ts"] = kept[0]["ts"]
    if not any(ev.get("type") in ("usage_info", "result") for ev in kept):
        # The run's totals live in its newest usage event; when that
        # fell in the omitted prefix (a long tool output followed it)
        # the reader would see no cost at all.  Carry it across: the
        # event is cumulative, so the latest one alone is exact.
        for ev in reversed(evs[:kept_from]):
            if ev.get("type") == "usage_info":
                kept = [ev, *kept]
                break
    return [note, *kept]


def _subagent_is_done(sub_task_id: Any) -> bool:
    """True when the sub-agent owning *sub_task_id* is no longer running.

    A task is running while its registered agent state is still active
    or its worker thread is alive — the same liveness predicate
    reattachment uses.

    Args:
        sub_task_id: The sub-agent's ``task_history`` row id (any type;
            non-str values are treated as done).

    Returns:
        True when no live agent is registered for *sub_task_id*.
    """
    if not (isinstance(sub_task_id, str) and sub_task_id):
        return True
    return locked_call(agent_state.STATE_LOCK, _no_live_state_locked, sub_task_id)


def _no_live_state_locked(task_id: str) -> bool:
    """Under ``STATE_LOCK``: no registered state for *task_id* is running."""
    state = agent_state.get(task_id)
    return state is None or not state.running()


def _run_since_removal(state: AgentState | None, removal_token: int) -> bool:
    """Under ``STATE_LOCK``: whether *state* is of a run admitted since its tab's row was removed.

    Such a run lists the tab with its chat next, and its state is none
    of the tab that was removed: no close marked it, and the registry
    has not listed the tab for it yet or did after the removal.  A tab
    that lost its chat to another is removed unmarked, its row listed
    before.  The registry is asked through ``AgentState.published``,
    which has the row's token from the row's change on: the state's
    ``publication`` is set as the run is announced, after that, and a
    tab that lost its chat in between was taken for one opened since.

    Args:
        state: The state the tab has now, if any.
        removal_token: The removal's clock token.
    """
    return (
        state is not None
        and not state.frontend_closed
        and (not state.published or state.published[0] > removal_token)
    )


def _claude_api_models(names: list[str]) -> dict[str, str]:
    """Return the API model of each ``cc/`` model of *names*, if an API key pays for its turns.

    Args:
        names: The ``cc/`` models of a list.

    Returns:
        The API model id a turn is priced under, by model name; empty
        when the Claude subscription pays.
    """
    from kiss.core.models.claude_code_model import claude_api_billed, claude_api_model

    if not claude_api_billed():
        return {}
    return {name: claude_api_model(name) for name in names}


def _codex_api_models(names: list[str]) -> dict[str, str]:
    """Return the API model of each ``codex/`` model of *names*, if an API key pays for its turns.

    Args:
        names: The ``codex/`` models of a list.

    Returns:
        The API model id a turn is priced under, by model name; empty
        when the ChatGPT plan pays.
    """
    from kiss.core.models.codex_model import codex_api_billed, codex_api_model

    if not codex_api_billed():
        return {}
    return {name: codex_api_model(name) for name in names}


# The readers of who pays for a CLI's turns, by the prefix of its models.
_CLI_API_MODEL_READERS: tuple[tuple[str, Callable[[list[str]], dict[str, str]]], ...] = (
    ("cc/", _claude_api_models),
    ("codex/", _codex_api_models),
)


def _api_billed_cli_prices(names: list[str]) -> dict[str, dict[str, Any]]:
    """Return the price fields of each ``cc/`` or ``codex/`` model of *names* an API key pays for.

    Who would pay for a turn launched now is the adapter's own reading
    (``claude_api_billed``, ``codex_api_billed``), taken once per CLI for
    the whole list as a launch takes it once per turn.  The models of a
    CLI whose turns the subscription pays for are left out.  An adapter
    is imported only for a list that holds its models: a daemon without
    the ``claude`` CLI does not load that adapter, and the SDK it
    imports, to list its models.

    A price here is a label and the list is what a page picks its model
    from, so no reading may cost the list: whatever stops the reading of
    one CLI (its adapter does not import, as with a broken Anthropic
    SDK, or a reading raises), that CLI's models keep their catalog
    price and the list is still served.

    Args:
        names: The catalog models a list offers.

    Returns:
        The fields that price an entry (:func:`_api_price_fields`), by
        model name.
    """
    prices: dict[str, dict[str, Any]] = {}
    for prefix, api_models_of in _CLI_API_MODEL_READERS:
        cli_names = [name for name in names if name.startswith(prefix)]
        if not cli_names:
            continue
        try:
            cli_prices = {
                name: _api_price_fields(api_model)
                for name, api_model in api_models_of(cli_names).items()
            }
        except Exception:
            logger.debug("Billing of the %s models could not be read", prefix, exc_info=True)
            continue
        prices.update(cli_prices)
    return prices


def _api_price_fields(api_model: str) -> dict[str, Any]:
    """Return the price fields of a picker entry whose turns are billed as *api_model*.

    The per-1M prices of the catalog entry such a turn is priced under.
    A name the catalog does not hold (``opus``, ``default``: only the CLI
    knows the model it runs) gets a ``cost_label``, which the picker
    prints in place of prices: a price not known here is not the zero of
    a subscription.

    Args:
        api_model: The API model id of a ``cc/`` or ``codex/`` model.

    Returns:
        ``inp`` and ``out``, or ``cost_label``, for the entry.
    """
    if not is_known_model(api_model):
        return {"cost_label": "API price"}
    input_price, output_price = get_model_prices(api_model)
    return {"inp": input_price, "out": output_price}


def _prewarm_task_dependencies() -> None:
    """Warm the lazily imported modules a first task would pay for.

    The first task after a daemon start used to spend several seconds
    between its ``task_history`` row allocation and the agent's first
    event: ``KISSAgent._reset`` imports the concrete model class (and
    its provider SDK) on demand, and ``_run_task_inner`` loads the
    config module lazily.  Importing them here — on a
    background daemon thread started from ``AgentServer.__init__`` —
    moves that cost to server startup, where nobody is waiting on it.

    Best-effort: a missing optional SDK or an import error must never
    affect server startup, so every import failure is only logged.

    The provider modules go through :func:`kiss.core.models.import_provider_module`,
    the lock the task threads' own lazy imports take: a first task that
    starts while this thread is still importing would otherwise walk
    the ``openai`` package's cyclic import graph from the other end and
    die at once with ``_DeadlockError``.
    """
    from kiss.core.models import import_provider_module

    for mod in (
        "kiss.core.models.anthropic_model",
        "kiss.core.models.openai_compatible_model",
        "kiss.core.models.openai_compatible_model2",
        "kiss.core.models.gemini_model",
        "kiss.core.user_config",
    ):
        try:
            import_provider_module(mod)
        except Exception:
            logger.debug("Prewarm import of %s failed", mod, exc_info=True)
    try:
        from kiss.core.models.model_info import get_available_models

        get_available_models()
    except Exception:
        logger.debug("Prewarm of the model registry failed", exc_info=True)


class AgentServer(
    _CommandsMixin,
    _TaskRunnerMixin,
    _MergeFlowMixin,
    _PrFlowMixin,
    _AutocompleteMixin,
):
    """Backend server behind the daemon's one WSS endpoint."""

    _orphan_sweep_thread: threading.Thread | None = None

    def __init__(self, printer: JsonPrinter | None = None) -> None:
        self.printer: JsonPrinter = printer or JsonPrinter()
        # Told the connection of a CHATS page that has this machine's rows
        # and is about to ask the registered machines for theirs
        # (``_get_history``); the daemon's API sets it, to be called from
        # the page's worker thread.
        self.history_fanout_started: Callable[[str], None] | None = None
        self.task_updates = TaskUpdateRunner(on_update=self._notify_history_changed)
        boot_ts = time.time()
        still_running: set[str] = set()
        # ``agent_states`` is process-global, so this constructor must
        # evict only the finished states a previous server left behind:
        # clearing the whole registry detached the live tasks of a
        # server that is still serving, orphaning their worktrees and
        # stranding their history rows (F08-5).
        with agent_state.STATE_LOCK:
            for task_id, state in list(agent_state.agent_states.items()):
                if state.busy():
                    still_running.add(task_id)
                else:
                    del agent_state.agent_states[task_id]
            if still_running:
                logger.warning(
                    "New AgentServer kept %d live task(s) registered; "
                    "their rows are exempt from the orphan sweep: %s",
                    len(still_running),
                    ", ".join(sorted(still_running)),
                )
        self._orphan_sweep_thread = threading.Thread(
            target=self._run_orphan_sweep,
            args=(still_running, boot_ts),
            name="orphan-task-sweep",
            daemon=True,
        )
        self._orphan_sweep_thread.start()
        threading.Thread(
            target=_prewarm_task_dependencies,
            name="task-dependency-prewarm",
            daemon=True,
        ).start()
        # Once per database: label the rows a history sync copied in
        # before task_history.machine existed with the machine they ran on.
        threading.Thread(
            target=_backfill_task_machines,
            name="task-machine-backfill",
            daemon=True,
        ).start()
        # From the daemon's start on: the Machines pane's load graph then
        # has the last minutes to show the first time it is looked at.
        machine_load.start()
        # The daemon-wide last-resort work dir.  A GUI-launched daemon
        # (launchd/systemd, `open -a`) can inherit cwd `/`, and a
        # poisoned environment can carry a root in KISS_WORKDIR;
        # falling back to a filesystem root would let every unstamped
        # command (and the @-mention file scan) span the whole disk,
        # so degrade to the user's home directory instead.
        _fallback_wd = os.environ.get("KISS_WORKDIR") or os.getcwd()
        if is_root_dir(_fallback_wd):
            _fallback_wd = os.path.expanduser("~")
        self.work_dir = _fallback_wd
        # The canonical shared tab registry (mirrored by every client).
        # The path is resolved through the persistence module's
        # redirectable KISS dir so tests point it at a scratch home.
        self.tab_registry = TabRegistry(
            Path(_persistence._KISS_DIR) / "tabs.json",
        )
        # The machine's browser streamed as a tab on every surface; idle
        # (no thread, no browser) until the first ``browserOpen``.
        self.browser_tabs = BrowserTabService(
            self.printer,
            Path(_persistence._KISS_DIR) / "browser-tab-profile",
        )
        # The remote webapp's terminal tabs: one pty shell each, owned
        # by the connection that opened it (``terminalOpen``).
        self.terminals = TerminalService(self.printer)
        # Rebind surviving chat views from the persisted registry so a
        # follow-up ``run`` after a daemon restart continues the tab's
        # chat instead of silently starting a fresh one.
        self._tab_chat_views: dict[str, str] = self.tab_registry.bindings()
        self.printer.end_subagent_view = self._end_subagent_view
        self.printer.tab_user = self.tab_user
        self.printer.tab_marks = self.tab_marks
        # ``tabs_state`` publication bookkeeping, all under the
        # condition: every registry mutation requests a generation,
        # one sender at a time ships snapshots until the generation on
        # the wire covers every request; see ``_broadcast_tabs_state``.
        self._tabs_state_cond = threading.Condition()
        self._tabs_state_requested = 0
        self._tabs_state_sent = 0
        self._tabs_state_sender: threading.Thread | None = None
        # The ``ack`` tokens of the ``openTab`` / ``closeTab`` commands
        # whose snapshot is still to go, each with the generation its
        # request drew and the user it was made for: that user's
        # snapshot covering that generation echoes the token in its
        # ``acks`` (A18-1).
        self._tabs_state_acks: list[tuple[int, str, str]] = []
        # The users a request is still to be answered for, each with
        # the generation of their latest one: their snapshot goes out
        # though it holds what they were sent last.
        self._tabs_state_askers: dict[str, int] = {}
        # What each connected user was sent last, kept by the sender:
        # a user who made no request is sent a snapshot that differs.
        self._tabs_state_told: dict[str, list[dict[str, str]]] = {}
        self._tab_opened_task_ids: dict[str, str] = {}
        self._autocommit_tabs: set[str] = set()
        self._pr_tabs: set[str] = set()
        # The model of a task whose command, tab and project name none
        # (``_refresh_default_model`` re-reads it).  The machine's: a
        # guest's is read each time it is asked for, for the models
        # that guest is offered (``_guest_default_model``).
        self._default_model = _load_default_model()
        # Counts, under ``_save_config_lock``, the saves of what the
        # model list is built from (the settings, the API keys, the
        # custom models): a list that one was saved under is built
        # again before a default is read for it
        # (``_refresh_default_model``).
        self._models_revision = 0
        self._state_lock = agent_state.STATE_LOCK
        # ``_cmd_run`` waits here while ``_history_deletes`` is non-zero
        # (see ``_CommandsMixin``).
        self._history_delete_done = threading.Condition(self._state_lock)
        # Raised (under ``_state_lock``) by the graceful-shutdown
        # sweep (``RemoteAccessServer._stop_active_agent_tasks``):
        # from then on ``_cmd_run``'s pre-start handshake cancels new
        # runs instead of starting their worker threads, so no run
        # can start AFTER the sweep and execute untrusted setup with
        # no watchdog (audit0903 F1).
        self._shutdown_stopping: bool = False
        # What a run this server admits is labelled with
        # (``AgentState.admitted_by``).  Not the server itself: the
        # registry of the runs is the process's, and a tab's state in
        # it would keep a stopped server in memory.
        self._admission = object()
        self._complete_seq: int = 0
        self._complete_seq_latest: dict[str, int] = {}
        self._complete_queue: (
            queue.Queue[tuple[str, int, str, str | None, str, str, str] | None] | None
        ) = None
        self._complete_worker: threading.Thread | None = None
        # Set by ``_stop_complete_worker`` (daemon shutdown): no request is
        # queued and no worker started from then on.
        self._complete_stopped: bool = False
        self._file_index = FileIndexRegistry()
        # Connection id -> token of its latest ``getFiles`` request.
        # Entries are short-lived: each is removed once the request it
        # names has been answered or abandoned (autocomplete.py), so
        # the map only ever holds connections with a build in flight.
        self._files_latest_request: dict[str, object] = {}
        self._last_active_file: dict[str, str] = {}
        self._last_active_content: dict[str, str] = {}

    def use_private_tab_registry(self, path: Path) -> None:
        """Own a private tab registry at *path* instead of the canonical one.

        The constructor binds every server to ``KISS_HOME/tabs.json``,
        the registry all clients mirror.  That file has exactly ONE
        owner — a registry loads it once and publishes its complete
        in-memory list on every mutation, so a second live registry on
        the same file overwrites the first one's tabs with its stale
        snapshot.  An EMBEDDED server that shares the KISS home with
        the canonical daemon (the channel launcher's private-endpoint
        daemon, ``_kiss_web_launcher._ensure_api_server``) therefore
        keeps its transient tabs in a registry of its own.

        Call before serving any client.  The chat views rebound from
        the canonical registry in the constructor are replaced by
        *path*'s, so a run on this server never continues a canonical
        tab's chat.

        Args:
            path: The JSON file backing this server's registry (a
                fresh or launcher-private location, never the
                canonical daemon's ``tabs.json``).
        """
        self.tab_registry = TabRegistry(path)
        self._tab_chat_views = self.tab_registry.bindings()

    def take_over_tabs(self, timeout: float) -> None:
        """Serve the tabs the last daemon left, as the one writer of their file.

        For the daemon that has just bound its port and has taken no
        command yet, see :meth:`TabRegistry.take_over`.  The chat views
        rebound in the constructor are rebound from the tabs read now
        when those are others.

        Args:
            timeout: The most seconds to wait for the daemon this one
                replaces to have written the file a last time.
        """
        if self.tab_registry.take_over(timeout):
            with self._state_lock:
                self._tab_chat_views = self.tab_registry.bindings()

    @staticmethod
    def _run_orphan_sweep(still_running: set[str], boot_ts: float) -> None:
        """Run the orphan-task recovery sweep (background thread body).

        Rewrites the ``"Agent Failed Abruptly"`` sentinel on
        ``task_history`` rows abandoned by a prior, now-dead process
        (see :func:`_recover_orphaned_tasks`).  Executed on the
        ``orphan-task-sweep`` daemon thread started by ``__init__`` so
        that SQLite lock contention (``busy_timeout`` is 30 s) or a
        slow sweep over a large database can never delay server
        startup — the WSS listeners must bind promptly after an
        ``install.sh`` daemon restart.  Best-effort: failures are
        logged and never propagate.

        Because the sweep runs asynchronously, a task can legitimately
        START (inserting a fresh sentinel row via ``_add_task``) after
        ``__init__`` returned but before this thread has executed its
        UPDATE.  Such a row belongs to the LIVE process and is not an
        orphan — rewriting it would mislabel a running task as
        ``"Task terminated unexpectedly (process killed)"`` and defeat
        the pre-emptive shutdown persistence in
        :meth:`RemoteAccessServer._stop_active_agent_tasks` (which
        conditions on the sentinel still being present).  The *boot_ts*
        cut-off scopes the sweep to rows created strictly before this
        server instance was constructed.

        The same thread then stamps ``is_side_channel`` on task-update
        child rows persisted by releases that predate the flag (see
        :func:`mark_legacy_updates_as_side_channels`); without the stamp
        a task digest lists each periodic update among the task's
        worker sub-agents.  It is another ``UPDATE`` behind the
        persistence write lock, so it must live here and never on the
        listener-binding path.

        Args:
            still_running: Task-history row ids owned by worker
                threads still alive in this process; exempt from the
                sweep.
            boot_ts: Epoch-seconds timestamp captured in ``__init__``
                before this thread was spawned.  Only rows whose
                ``timestamp`` column is strictly older are eligible
                for the sweep.
        """
        from kiss.agents.sorcar.persistence import _close_thread_db

        try:
            _recover_orphaned_tasks(still_running, created_before=boot_ts)
        except Exception:  # pragma: no cover — best-effort sweep
            logger.exception(
                "orphan-task recovery sweep failed; continuing startup",
            )
        try:
            stamped = mark_legacy_updates_as_side_channels()
            if stamped:
                logger.info(
                    "Stamped %d legacy task-update rows as side channels",
                    stamped,
                )
        except Exception:
            logger.warning("could not stamp legacy task-update rows", exc_info=True)
        finally:
            _close_thread_db()

    def drop_connection_state(self, conn_id: str) -> None:
        """Discard the per-connection state of a closed connection.

        Called by :class:`RemoteAccessServer` when a client connection
        (one per browser tab) goes away, so the
        per-connection active-file snapshots and autocomplete sequence
        counters do not accumulate forever in a long-lived daemon.
        Nor do the tabs the connection named that the registry lists
        nowhere stay open: each that no other connection shows is a
        closed one of its user's from now on
        (:meth:`TabRegistry.left <kiss.server.tab_registry.TabRegistry.left>`),
        which makes room when that user names one tab more than the
        registry keeps for a user.  The chats its KISS Office tabs
        asked a model are stopped
        (:func:`kiss.server.office_ai.drop_connection`).

        The tabs it addressed, as a local client or as another daemon's
        stream, are no longer registered to it
        (:meth:`WebPrinter.unregister_local_tabs`).  A busy tab closed
        here keeps its task's subscription for the clients that
        addressed it (:meth:`_drop_tab_state_locked`): when the
        connection was the last of them, the subscription is dropped
        as the close would have dropped it, instead of serving nobody
        until the task ends.  Both happen in the lock section the
        close decides in, so the two never disagree.

        Args:
            conn_id: The connection id that was stamped (as ``connId``)
                on every command from the departed connection.  An
                empty id is ignored — it is the shared key used by
                direct callers (tests) and must survive.
        """
        if not conn_id:
            return
        with self._state_lock:
            self._last_active_file.pop(conn_id, None)
            self._last_active_content.pop(conn_id, None)
            self._complete_seq_latest.pop(conn_id, None)
            # The file-picker request token is normally popped by the
            # scan that answers it, but a scan that failed (A-C1) or
            # is still in flight when the window closes would leave
            # the departed connection's entry behind forever.
            self._files_latest_request.pop(conn_id, None)
            unregister = getattr(self.printer, "unregister_local_tabs", None)
            for tab_id in unregister(conn_id) if unregister is not None else ():
                state = agent_state.find_by_tab(tab_id)
                if (
                    state is not None
                    and state.frontend_closed
                    and state.busy()
                    and not self._headless_client_task(tab_id, state)
                ):
                    self._printer_cleanup_tab(tab_id)
        self.tab_registry.left(conn_id)
        office_ai.drop_connection(conn_id)

    def _broadcast_tabs_state(self, ack: str = "", user: str | None = None) -> None:
        """Send the full tab registry snapshot to the clients it is for.

        Called after every registry mutation (open, close, rebind,
        retitle).  Every client of a machine of one user gets it.
        Where the machine has guests, each user's snapshot holds that
        user's tabs, and goes to the clients of the user the request
        is made for and of a user whose tabs the mutation changed
        (:meth:`_send_tabs_state_settled`): a snapshot of one's own
        tabs that came whenever anybody opened or closed a tab told
        when the others are at work.  Each client reconciles
        their local tab bar against the full snapshot (idempotent and
        self-healing), so deltas are never needed.  The explicit empty
        ``tabId`` stamp routes the event through the printer's
        verbatim all-clients path — never recorded or persisted, and
        immune to the thread-local task-id injection when a mutation
        happens inside a task thread.

        Commands from different connections run concurrently, and a
        thread descheduled between its snapshot and its send could
        publish a snapshot OLDER than one another thread already sent;
        clients apply every snapshot verbatim, so the stale one closed
        the newer thread's freshly opened tab on every surface
        (conc1018 H2-F1).  Hence the mutation only REQUESTS a
        generation (``_tabs_state_requested``), and a single sender at
        a time (``_tabs_state_sender``) takes the snapshot and ships
        it, looping while the generation on the wire
        (``_tabs_state_sent``) is behind the requests
        (:meth:`_send_tabs_state_settled`): a snapshot taken by the
        sender after a request always reflects that mutation, and two
        snapshots never overtake each other.  Nobody waits for another
        thread's in-flight send (a close or a publication landing
        inside a run's publication returns at once): when a sender is
        busy, the request alone makes its next snapshot cover the
        caller's mutation.

        Args:
            ack: The ``ack`` token of the client command this mutation
                answers (``""`` for none): the snapshot covering the
                request echoes it in its ``acks``, so the sender keeps
                its optimistic open / close until the snapshot that
                reflects the command, not merely the next few.
            user: The user the request is made for, who is sent a
                snapshot whatever it holds: a guest's address, ``""``
                for the owner.  ``None`` for the user the calling code
                runs for (:mod:`kiss.core.user_context`).
        """
        if user is None:
            from kiss.core import user_context

            ctx = user_context.current()
            user = ctx.user if ctx is not None else ""
        locked_call(self._tabs_state_cond, self._tabs_state_request, ack, user)
        self._send_tabs_state_settled()

    def _publish_tabs_state(self, ack: str = "", user: str | None = None) -> None:
        """Broadcast the registry, and return only once a snapshot taken
        after the caller's mutation is on the wire.

        A publication's snapshot holds its own tab, and must precede
        the tab's status and transcript broadcasts: a mirroring client
        never receives events for a tab it has not yet seen in
        ``tabs_state``.  The caller waits for the current sender to
        ship every request made so far (its own among them); when
        there is no live sender (the sender was interrupted, or has
        quit), the caller sends it itself.

        Args:
            ack: As for :meth:`_broadcast_tabs_state`.
            user: As for :meth:`_broadcast_tabs_state`.
        """
        if user is None:
            self._broadcast_tabs_state(ack)
        else:
            self._broadcast_tabs_state(ack, user)
        while not locked_call(self._tabs_state_cond, self._await_tabs_state_sent):
            self._send_tabs_state_settled()

    def _send_tabs_state_settled(self, resend_if_interrupted: bool = True) -> None:
        """Send snapshots until the generation on the wire covers every request.

        Returns at once when another live thread is sending (its loop
        covers this thread's request).  Otherwise this thread is the
        sender until its loop finds nothing left to send, where it
        hands the role back under the condition.  A registry mutation
        can run on a task thread, where the runner's Stop injects
        ``KeyboardInterrupt`` at any bytecode (see ``kiss.core.locked``),
        so the role is also handed back in the ``finally``; a request
        the interrupted sender leaves unsent is resent by a helper
        thread, which nobody can interrupt, because the requester may
        be a close that is long gone and waits for nothing.

        Args:
            resend_if_interrupted: Spawn the helper thread on an
                exceptional exit with a request left unsent.  The
                helper itself passes ``False`` so a printer that fails
                every send does not respawn helpers forever.
        """
        try:
            while True:
                claim = locked_call(self._tabs_state_cond, self._tabs_state_next)
                if claim is None:
                    return
                generation, asked = claim
                # One snapshot per connected user, of that user's tabs,
                # each taken after the requests it covers.  It goes to
                # the users a covered request was made for, with their
                # own tokens, and to a user whose tabs somebody else
                # changed (a share taken back unpins a tab).  Nobody
                # else gets one: it would tell them when another user
                # opens or closes a tab.
                users = self.printer.connected_users()
                for user in users:
                    tabs = self.tab_registry.snapshot(user)
                    if user not in asked and tabs == self._tabs_state_told.get(user, []):
                        continue
                    self.printer.broadcast_to_user(
                        user,
                        {
                            "type": "tabs_state",
                            "tabs": tabs,
                            "acks": asked.get(user, []),
                            "tabId": "",
                        },
                    )
                    # After the send: one that a Stop cut is made again.
                    self._tabs_state_told[user] = tabs
                for gone in self._tabs_state_told.keys() - set(users):
                    del self._tabs_state_told[gone]
                locked_call(self._tabs_state_cond, self._tabs_state_mark_sent, generation)
        finally:
            unsent = locked_call(self._tabs_state_cond, self._tabs_state_abandon)
            if unsent and resend_if_interrupted:
                threading.Thread(
                    target=self._send_tabs_state_settled,
                    args=(False,),
                    name="tabs-state-resend",
                    daemon=True,
                ).start()

    def _tabs_state_request(self, ack: str = "", user: str = "") -> None:
        """Under ``_tabs_state_cond``: request a snapshot taken from now on.

        Args:
            ack: The token the snapshot covering this request echoes
                (``""`` for none).
            user: The user the request is made for (``""`` for the
                owner), whose snapshot echoes the token.
        """
        self._tabs_state_requested += 1
        self._tabs_state_askers[user] = self._tabs_state_requested
        if ack:
            self._tabs_state_acks.append((self._tabs_state_requested, ack, user))

    def _tabs_state_next(self) -> tuple[int, dict[str, list[str]]] | None:
        """Under ``_tabs_state_cond``: claim or keep the sender role.

        Returns:
            The generation the next snapshot will cover and, for each
            user a request it covers was made for, the tokens that
            user's snapshot echoes (every token still pending was
            requested, after its mutation, before the snapshot is
            taken), or ``None``
            when nothing is left to send (the role is handed back) or
            another live thread holds the role.
        """
        me = threading.current_thread()
        sender = self._tabs_state_sender
        if sender is not None and sender is not me and sender.is_alive():
            return None
        if self._tabs_state_sent >= self._tabs_state_requested:
            self._tabs_state_sender = None
            self._tabs_state_cond.notify_all()
            return None
        self._tabs_state_sender = me
        asked: dict[str, list[str]] = {user: [] for user in self._tabs_state_askers}
        for _gen, ack, user in self._tabs_state_acks:
            asked[user].append(ack)
        return self._tabs_state_requested, asked

    def _tabs_state_mark_sent(self, generation: int) -> None:
        """Under ``_tabs_state_cond``: a snapshot covering *generation* is on the wire.

        The tokens that snapshot echoed are answered, and the users
        it was asked for; what an interrupted sender never shipped
        stays for the resend.
        """
        self._tabs_state_sent = max(self._tabs_state_sent, generation)
        self._tabs_state_acks = [entry for entry in self._tabs_state_acks if entry[0] > generation]
        self._tabs_state_askers = {
            user: asked for user, asked in self._tabs_state_askers.items() if asked > generation
        }
        self._tabs_state_cond.notify_all()

    def _tabs_state_abandon(self) -> bool:
        """Under ``_tabs_state_cond``: hand back the sender role if this thread holds it.

        Returns:
            Whether a request was left unsent (always ``False`` after a
            normal exit, where :meth:`_tabs_state_next` handed the
            role back only once everything was sent).
        """
        if self._tabs_state_sender is not threading.current_thread():
            return False
        self._tabs_state_sender = None
        self._tabs_state_cond.notify_all()
        return self._tabs_state_sent < self._tabs_state_requested

    def _await_tabs_state_sent(self) -> bool:
        """Under ``_tabs_state_cond``: wait until every request so far is on the wire.

        Returns:
            ``False`` when no live sender exists before then: the
            caller sends itself.
        """
        generation = self._tabs_state_requested
        while self._tabs_state_sent < generation:
            sender = self._tabs_state_sender
            if sender is None or not sender.is_alive():
                return False
            self._tabs_state_cond.wait(timeout=1.0)
        return True

    def _registry_update_tab(
        self,
        tab_id: str,
        *,
        chat_id: str | None = None,
        title: str | None = None,
        work_dir: str | None = None,
        scope_work_dir: str | None = None,
        task_id: str | None = None,
        create: bool = False,
        by_run: bool = False,
        if_generation: int | None = None,
        published: list[int] | None = None,
    ) -> int:
        """Update the shared registry and broadcast when it changed.

        Binding a chat displaces any other tab bound to the same chat
        (the registry enforces the one-tab-per-chat invariant); the
        displaced tabs' server-side state is released here exactly as
        an explicit ``closeTab`` would.

        Returns:
            This publication's OWN generation token, captured inside
            the registry's locked update (``0`` when nothing was
            published).  A caller that may need to UNDO its own
            publication (``_cmd_run``'s compensating close) passes it
            to ``TabRegistry.close_tab_if_generation`` so a later
            publication by anyone else invalidates the undo.  A
            post-hoc ``generation()`` lookup would be racy — it could
            observe a LATER publisher's stamp and hand the undo a
            token that deletes that publisher's tab (gpt-5.6-sol
            review 3, introduced bug 1).

        Args:
            tab_id: The shared tab identifier.
            chat_id: New chat binding (``None`` keeps the current one).
            title: New title (``None``/empty keeps the current one).
            work_dir: New working directory (``None``/empty keeps it).
            scope_work_dir: The workspace a standalone API dispatch was
                issued from, distinct from *work_dir*.  Informational:
                every client shows every registry tab
                (:meth:`TabRegistry.update_tab`).  ``None``/empty keeps
                the current value.
            task_id: The specific historical task the tab shows
                (``None`` keeps the current value, ``""`` clears it).
            create: Register the tab first when it is unknown.
            by_run: The binding is that of a task started in the tab,
                which keeps the picks made for a new chat's first task
                (:meth:`TabRegistry.update_tab`).
            if_generation: The publication the tab must still be at for
                anything to be published (:meth:`TabRegistry.update_tab`).
            published: The list the returned token is added to as the
                rows change (:meth:`TabRegistry.update_tab`), for the
                caller a Stop keeps from reading what is returned.
        """
        # Filled as the rows change: a task's Stop (a script's override is
        # published on the task's thread) is raised once they have, and the
        # tabs displaced by then are released and told all the same.
        displaced: list[tuple[str, int]] = []
        # Until the registry answers: a call that raises may have changed the rows.
        changed = True
        try:
            changed, _, generation = self.tab_registry.update_tab(
                tab_id,
                chat_id=chat_id,
                title=title,
                work_dir=work_dir,
                scope_work_dir=scope_work_dir,
                task_id=task_id,
                create=create,
                by_run=by_run,
                if_generation=if_generation,
                displaced=displaced,
                published=published,
            )
        finally:
            for old_tab_id, removal_token in displaced:
                self._drop_tab_state(old_tab_id, removal_token=removal_token)
            if changed or displaced:
                self._publish_tabs_state()
        return generation

    def ready_tab_sync(
        self,
        restored: list[dict[str, str]],
        user: str = "",
    ) -> tuple[list[tuple[str, str, str]], bool]:
        """Synchronize a (re)connecting client with the tabs of its user.

        Adopts the client's legacy ``restoredTabs`` when its user has
        no tab and the registry never had a tab list
        (:meth:`TabRegistry.merge_if_empty`: one-time migration from
        pre-registry clients),
        rebinds the in-memory chat views from the registry, and
        broadcasts the canonical ``tabs_state`` snapshots.

        Args:
            restored: Sanitized ``restoredTabs`` entries from the
                client's ``ready`` command.
            user: Whose tabs the client is told: a guest's address,
                ``""`` for the owner.

        Returns:
            ``(bound, adopted)``.  ``bound`` holds ``(tab_id, chat_id,
            task_id)`` triples for every chat-bound tab of *user* — the
            caller replays each to the (re)connecting client so it
            converges on the transcripts the other clients show.
            ``task_id`` is the specific historical task the tab was
            resumed to (``""`` when the tab tracks the chat's latest
            task); replaying it verbatim keeps a tab pinned to an
            older task from being silently switched to the chat's
            latest task by any client's reconnect.  ``adopted`` is
            ``True`` when this call seeded the user's tabs from
            *restored*: the tabs are then new to EVERY connected
            client of the user, so the caller broadcasts their replays
            instead of scoping them to the announcing connection.
        """
        adopted = self.tab_registry.merge_if_empty(restored, user)
        # The registry is read in the ``_state_lock`` section that
        # writes the views (as ``_defer_replay`` does): a ``closeTab``
        # landing between a read and the write would have its teardown
        # undone, the closed tab left a viewer of its chat for good.
        with self._state_lock:
            bound = self.tab_registry.bound_tabs(user)
            for tab_id, chat_id, _task_id in bound:
                self._tab_chat_views.setdefault(tab_id, chat_id)
        # Named for a guest: this runs for the connection, not for a command of the guest's.
        self._publish_tabs_state(user=user or None)
        return bound, adopted

    def tab_user(self, tab_id: str) -> str:
        """Return whose chat tab *tab_id* is; the printer's ``tab_user``.

        Asked of the registry in use (:meth:`use_tab_registry` may
        replace it), under the registry's lock alone.

        Args:
            tab_id: A chat tab or a sub-agent's tab.

        Returns:
            A guest's address, or ``""`` for the owner of the machine.
        """
        return self.tab_registry.user_of(tab_id)

    def _tab_address(self, tab_id: str) -> str:
        """Return the address the user of *tab_id* acts under here; ``""`` for the owner.

        A guest of another daemon, whose tabs are kept under
        ``peer <address>`` (:func:`~kiss.server.tab_registry.peer_user`),
        acts here under that address: the commands that daemon forwards
        for them are stamped with it.
        """
        return address_of(self.tab_user(tab_id))

    def _tab_viewer(self, tab_id: str) -> access.Viewer:
        """Return who *tab_id* is shown to: what its user is to the access rules.

        What is replayed into a tab and streamed to it is what that
        viewer may read, whoever sent the command that asked for it
        (the ``resumeSession`` the daemon builds itself at ``ready``
        included).
        """
        return access.viewer_of({}, self._tab_address(tab_id))

    def _may_follow(self, tab_id: str, state: AgentState) -> bool:
        """Report whether *tab_id* may be sent what the run of *state* emits.

        ``access.may_follow`` for the tab's user; a run is its own
        tab's user's.  Asks the history database, unless the tab is the
        owner's of a machine that never had a guest.
        """
        return access.may_follow(
            self._tab_viewer(tab_id), str(state.task_id or ""), self._tab_address(state.tab_id),
        )

    def tab_marks(self, tab_id: str) -> dict[str, str]:
        """Return the ``access`` and ``sharedBy`` of the ``status`` frames of *tab_id*.

        The printer's ``tab_marks``: what the tab's user may do in the
        chat the registry binds the tab to (a sub-agent's tab: its chat
        tab), which is what the replay of that chat said
        (:meth:`_replay_session`).  Nothing for a tab the registry
        binds to no chat: the page keeps what the tab's replay said.

        Read under the registry's lock alone, like :meth:`tab_user`: a
        frame is sent under whatever locks its sender holds.

        Args:
            tab_id: A chat tab or a sub-agent's tab.
        """
        chat_id = self.tab_registry.bindings().get(tab_id.split("__sub_", 1)[0], "")
        if not chat_id:
            return {}
        return _access_marks(access.tab_access(self._tab_viewer(tab_id), chat_id))

    def _unpin(self, tab_id: str, task_id: str) -> None:
        """Take the pin of *tab_id* on *task_id* back on every surface.

        For a task the tab's user may not read (a share was taken
        back): the tab then shows what its user may read of the chat.
        """
        with self._state_lock:
            if self._tab_opened_task_ids.get(tab_id) == task_id:
                del self._tab_opened_task_ids[tab_id]
            unpinned = self.tab_registry.unpin_task(tab_id, task_id, save=False)
        if unpinned:
            self.tab_registry.flush()  # with the lock free (:meth:`TabRegistry.pick`)
            self._publish_tabs_state()

    def revoke(self, grantee: str | None = None) -> None:
        """Show the tabs of *grantee* what they may see now.

        Called after something stopped being shared with *grantee* or
        is shared in another mode.  This daemon serves one user, the
        owner, with whom nothing is shared and whose tabs lose nothing:
        nothing is done.  A daemon that serves several users has the
        tabs of *grantee* follow the change.

        Args:
            grantee: The address the share was with; ``None`` for
                everybody, after a change that is about no one user (a
                chat left a project that is shared).
        """

    def _tab_model(self, tab_id: str) -> str:
        """Return the model picked in *tab_id*, else the default model of the tab's user.

        The pick is the tab registry's, asked without ``_state_lock``:
        the registry writes ``tabs.json`` under its own lock, and a
        slow write of another tab's pick would stall every command
        that waits for ``_state_lock`` were it held here.

        Args:
            tab_id: The frontend tab identifier string.

        Returns:
            The model name.
        """
        return self.tab_registry.picks(tab_id)[1] or self._tab_default_model(tab_id)

    def _tab_default_model(self, tab_id: str) -> str:
        """Return the default model of the user of *tab_id*; of whoever is current for no tab.

        The machine's for its owner, a guest's own for a guest
        (:meth:`_guest_default_model`, which says where it may be
        called).
        """
        return self._guest_default_model(tab_id) or self._default_model

    def _guest_default_model(self, tab_id: str) -> str:
        """Return the default model of the guest *tab_id* is a tab of; ``""`` for the owner's.

        For no tab, of whoever is current (:mod:`kiss.core.user_context`).
        This daemon serves one user, the owner, whose default is the
        machine's (``_default_model``): ``""`` for every tab.  A daemon
        that serves several users answers a guest's own default here.

        Call it with neither ``_save_config_lock`` nor ``_state_lock``
        held (a guest's default takes a read of the settings).  It
        does not raise: the end of a run asks it for the tab's picker
        and must go on to release the run.
        """
        return ""

    def _tab_chat_id_locked(self, tab_id: str) -> str:
        """Under ``_state_lock``: the chat *tab_id* shows, or ``""``.

        The chat the tab's view binds (``_tab_chat_views``: a run's
        start, a resumed session), else the chat of the run launched
        from the tab.  A run whose tab a replay bound to another chat
        goes on unseen there (:meth:`_shown_own_state_locked`), and
        what the tab navigates, completes or acts on is the chat it
        shows.
        """
        if chat_id := self._tab_chat_views.get(tab_id, ""):
            return chat_id
        state = agent_state.find_by_tab(tab_id) if tab_id else None
        return state.chat_id if state is not None else ""

    def _handle_command(self, cmd: dict[str, Any]) -> None:
        """Dispatch a client command to the appropriate handler."""
        for field in ("tabId", "workDir", "connId"):
            value = cmd.get(field)
            if value is not None and not isinstance(value, str):
                cmd[field] = ""
        cmd_type = cmd.get("type", "")
        handler = self._HANDLERS.get(cmd_type) if isinstance(cmd_type, str) else None
        if handler is not None:
            self._bring_back_named(cmd)
            handler(self, cmd)
        else:
            event: dict[str, Any] = {"type": "error", "text": f"Unknown command: {cmd_type}"}
            tab_id = cmd.get("tabId")
            if tab_id is not None:
                event["tabId"] = tab_id
            self._broadcast_to_conn(event, cmd.get("connId", ""))

    @staticmethod
    def _bring_back_named(cmd: dict[str, Any]) -> None:
        """Move the chat or the task that *cmd* names back from the archive, if it is there.

        A chat that nobody used for a month lies in the archive of the
        history (:mod:`kiss.agents.sorcar.history_archive`), where a
        search of the prompts still finds it.  The command that opens,
        continues, marks or deletes such a match finds its rows in the
        live database like any other chat's: they are moved back before
        its handler runs.  A chat that could not be moved back (logged)
        is left to the handler, which answers as for one it does not find.

        Args:
            cmd: A client command; its ``chatId``, ``taskId`` and
                ``continueTaskId`` are looked up when they are strings.
        """
        named = [(cmd.get("chatId"), cmd.get("taskId")), ("", cmd.get("continueTaskId"))]
        for chat_id, task_id in named:
            try:
                _persistence._bring_back(chat_id if isinstance(chat_id, str) else "", task_id)
            except Exception:
                logger.warning(
                    "could not look in the archive for %r", cmd.get("type"), exc_info=True,
                )

    def _refresh_default_model(self) -> tuple[list[dict[str, Any]], str]:
        """List the models offered now and re-read their default model; adopt the machine's.

        The default is the Settings sheet's "Default model", else its
        stand-ins (:func:`~kiss.agents.sorcar.persistence._load_default_model`);
        a model picked in a chat is that chat's alone and never changes
        it.  The file is read again for every ``models`` reply and every
        new chat: a ``saveConfig`` just stored a new default, or another
        process did.

        A source that names a model this daemon does not offer (one an
        update dropped from the catalog, a custom model since removed)
        is passed over for the next one.  When the last of them, the
        catalog's model for the configured credentials, is not offered
        either, the default is the first model offered that is no
        model-routing SEA (a SEA is a valid pick but never what a stale
        default lands on), and the catalog's all the same when nothing
        is offered.

        Read and adopted under ``_save_config_lock``, the lock a
        ``saveConfig`` writes the file under, so a value read before a
        save is never adopted after the one read after it.  The list is
        built outside that lock (a SEA may be slow to say whether it is
        a model) and is built again when what it is built from was
        saved meanwhile (``_models_revision``): checked against the
        older list, a default the save removed (the model of the custom
        endpoint it replaced) would be adopted again after the save's
        own list passed it over.  That lock
        comes before ``_state_lock`` (the lock on the path of every
        tab's commands, which no file read is made under): call this
        with neither held.  While the file cannot be read, the default
        it gave last stands: taken for a file that names no model, it
        would put new chats on the catalog's model until it reads
        again.  Only a default that is no longer offered (the model of
        an endpoint that file names) gives way to the catalog's.

        The default is the one of whoever is current, the one the list
        was built for (:mod:`kiss.core.user_context`), and only a list
        built for the owner adopts it as the machine's.  A guest is
        offered no model-routing SEA off the guests' list
        (``sea_commands.model_seas``): when the machine's default is
        such a SEA, the guest's is the next source's, and the machine's
        stays what its owner set.  Adopted as the machine's, every list
        built for a guest moved the owner's tasks that name no model to
        the guest's default until the owner's next list.  While the
        file cannot be read, a guest's default is the machine's last
        too, when the guest is offered it.

        Returns:
            The models this daemon offers whoever is current
            (:meth:`_offered_models`) and the default model of whoever
            is current: what a ``models`` reply lists and names as
            ``selected``, and the model a new chat shows.
        """
        from kiss.core import user_context

        for_owner = user_context.current() is None
        while True:
            with self._save_config_lock:
                revision = self._models_revision
            offered = self._offered_models()
            names = [str(entry["name"]) for entry in offered]
            with self._save_config_lock:
                if revision != self._models_revision:
                    continue
                try:
                    model = _load_default_model(strict=True, offered=names)
                except OSError:
                    logger.debug("Default model not re-read: config.json unreadable", exc_info=True)
                    model = self._default_model
                if model not in names:
                    model = get_default_model()
                    if model not in names:
                        model = next(
                            (str(e["name"]) for e in offered if e["vendor"] != "Router"), model,
                        )
                if for_owner:
                    with self._state_lock:
                        self._default_model = model
                return offered, model

    def _printer_cleanup_tab(
        self, tab_id: str, keep_task_id: str = "", headless: bool = False,
    ) -> None:
        """Under ``_state_lock``: drop the printer's per-tab subscriptions/state for *tab_id*.

        Resolved via ``getattr`` because some duck-typed test printers
        implement only the broadcast/subscribe subset of the printer
        protocol.

        Args:
            tab_id: The frontend tab identifier to clean up.
            keep_task_id: A task whose subscription of *tab_id* is
                kept (see :meth:`JsonPrinter.cleanup_tab`).
            headless: The kept subscription serves a local client only;
                the tab shows on no surface.
        """
        # The tab's own run, kept for its client while the tab shows
        # another chat: noted before the cleanup makes the tab headless
        # and until another cleanup of the tab is over
        # (:meth:`WebPrinter.keep_unshown`).
        unshown = headless and bool(keep_task_id) and self._shown_own_state_locked(tab_id) is None
        keep_unshown = getattr(self.printer, "keep_unshown", None)
        if unshown and keep_unshown is not None:
            keep_unshown(tab_id, keep_task_id)
        cleanup_tab = getattr(self.printer, "cleanup_tab", None)
        if cleanup_tab is not None:
            cleanup_tab(tab_id, keep_task_id, headless)
        if not unshown and keep_unshown is not None:
            keep_unshown(tab_id, "")

    def _headless_client_task(self, tab_id: str, state: AgentState) -> str:
        """Return the task whose stream a local client still needs on the closed *tab_id*.

        A ``daemon_client`` run waits for its task's events on the
        connection that addressed the run's own tab: those copies are
        its only way to see the result.  A web app closing that tab
        hides the task, it does not end it, so the running task's
        subscription of the tab is kept (headless, see
        :meth:`JsonPrinter.cleanup_tab`) instead of leaving the client
        to report an empty failure at the terminal status (audit1101
        S4 F2).

        Args:
            tab_id: The tab being closed.
            state: The tab's busy state.

        Returns:
            ``state.task_id`` when a connected local client addressed
            the tab, else ``""``.
        """
        addressed = getattr(self.printer, "local_client_addressed", None)
        if addressed is None or not addressed(tab_id):
            return ""
        return str(state.task_id or "")

    def _launching_tab_headless(self, tab_id: str, state: AgentState) -> bool:
        """Return whether *tab_id*, the tab *state*'s run was launched from, shows on no surface.

        Its subscription is then headless (:meth:`JsonPrinter.cleanup_tab`):
        the tab's copies of the run's stream go to local clients only,
        the one that addressed the tab among them, and to no browser
        of this machine (another daemon's stream that addressed the
        tab still gets them, :meth:`WebPrinter.keep_unshown`).
        That is a tab closed on every surface, and the tab a local
        client dispatched a sub-agent in.  A sub-agent has no registry
        tab (``_cmd_run``): every surface shows it in a tab of its own,
        opened on the run's ``new_tab``, so a copy for the dispatcher's
        tab sends each of its events once more for a tab no page has.
        The tab of a sub-agent another daemon dispatched over its
        stream (``machine=``) stays a viewer: that daemon relays the
        tab's copies to its client
        (:meth:`WebPrinter.only_local_clients_addressed`).

        Args:
            tab_id: The tab the run was launched from.
            state: The run's state.
        """
        only_local = getattr(self.printer, "only_local_clients_addressed", None)
        return state.frontend_closed or (
            state.is_subagent and only_local is not None and only_local(tab_id)
        )

    def _offered_models(self, sea: str | None = None) -> list[dict[str, Any]]:
        """Return the models this daemon offers, as the entries of the ``models`` reply.

        In the picker's order: the model-routing SEAs, the custom models
        of the settings, the custom endpoint's model, the catalog's
        models a configured credential can run.  A default model must
        be one of them (:meth:`_refresh_default_model`, ``saveConfig``).
        The entries are without their pick counts and dates: nothing
        here reads the history database, so a new chat and a
        ``saveConfig`` never wait for a writer of it.

        A ``cc/`` or ``codex/`` model is free in the catalog: its turns
        bill the subscription.  When a turn launched now would bill an
        API key instead (the subscription switch off and a key for the
        CLI to use), its entry is priced as the turn is
        (:func:`_api_billed_cli_prices`).

        Args:
            sea: The one SEA to ask whether it is a model, by its command
                name, instead of every registered one; the list then
                holds no other SEA (``sea_commands.model_seas``).  A
                ``saveConfig`` passes the default model it names, so its
                answer waits for one check at most, never for a listing.

        Returns:
            One entry per model: its ``name``, prices and ``vendor``
            (``"Router"`` for a SEA), and for a custom one its endpoint
            with the endpoint's key and headers when the list is built
            for the owner.  They are the machine's: a list built for a
            guest (:mod:`kiss.core.user_context`) names the model
            without them (the address of the owner's endpoint is the
            owner's to know, like its key).
        """
        models_list: list[dict[str, Any]] = []
        catalog_names = ranked_function_calling_models()
        cli_prices = _api_billed_cli_prices(catalog_names)
        registered = _guests_registry()
        for name in catalog_names:
            # What a run of whoever the list is built for pays for the name
            # (a guest kept from an endpoint of the machine's under it pays
            # the catalog's prices), by the one reading of the registry.
            input_price, output_price = get_model_prices(name, registered)
            entry: dict[str, Any] = {
                "name": name,
                "inp": input_price,
                "out": output_price,
                "vendor": model_vendor(name)[0],
            }
            if name in cli_prices:
                entry.update(cli_prices[name])
            models_list.append(entry)

        from kiss.core import model_access, user_context
        from kiss.core.user_config import (
            _parse_custom_headers,
            get_custom_model_entry,
            load_config,
        )

        for_owner = user_context.current() is None
        cfg = load_config()
        custom = get_custom_model_entry(cfg)
        if custom:
            # Its runs are billed by a registry entry of the same name
            # (``custom/<tail>`` saved in MY_MODELS.json) when there is
            # one: the row carries those prices, else none.
            custom["inp"], custom["out"] = get_model_prices(custom["name"])
            if not for_owner:
                custom["endpoint"] = ""
            models_list.insert(0, custom)

        # Settings-panel custom models (~/.kiss/MY_MODELS.json entries
        # carrying an endpoint) are selectable right away — they are not
        # in MODEL_INFO until the next restart, so the picker lists them
        # from the file, shaped exactly like the config-based custom
        # entry above.  Names already listed (a catalog model the entry
        # merely overrides) are left as the catalog reported them.
        # An entry is listed at the prices a run on it is billed at (its
        # own, or those of the catalog model its name resolves to): a
        # model registered at $3/$15 per 1M must not read as free.
        # A guest of the machine is listed the ones its owner shares with
        # them (``model_access.custom_model_usable``), as for the custom
        # endpoint above (``get_custom_model_entry``).
        listed_names = {m["name"] for m in models_list}
        for cm in list_custom_models():
            if (
                not cm["endpoint"]
                or cm["name"] in listed_names
                or not model_access.custom_model_usable(cm["name"])
            ):
                continue
            input_price, output_price = get_model_prices(cm["name"], registered)
            models_list.insert(
                0,
                {
                    "name": cm["name"],
                    "inp": input_price,
                    "out": output_price,
                    "vendor": "Custom",
                    "endpoint": cm["endpoint"] if for_owner else "",
                    "api_key": cm["api_key"] if for_owner else "",
                    "extra_headers": _parse_custom_headers(cm["headers"]) if for_owner else {},
                },
            )

        # A SEA whose ``register_as_model()`` returns True (``autorouter``,
        # ``bestrouter``) is listed under its command name but is not a
        # model: picking it runs every task through the SEA
        # (``_picker_sea`` in the task runner) on catalog models —
        # so the entries are offered only when at least one catalog model
        # is runnable.  They head the list.
        routers = sea_commands.model_seas(sea) if catalog_names else {}
        models_list[:0] = [
            {
                "name": name,
                "inp": 0,
                "out": 0,
                "vendor": "Router",
                "cost_label": "routes by its own protocol",
            }
            for name in routers
        ]
        return models_list

    def _get_models(self, conn_id: str = "", generation: int = 0) -> None:
        """Send available models list with usage counts and pricing.

        Each model carries how often it was picked (``uses``) and when
        last (``last``, epoch seconds, 0 for never or not known): the
        picker lists the models picked last first, then the others
        ever picked by how often.  The picks counted are the owner's
        (a guest's are not recorded, ``_cmd_select_model``), so a list
        built for a guest (:mod:`kiss.core.user_context`) says 0 of
        every model: which models the owner uses, how often and when
        last is not the guest's to read.

        Stamped with the requesting connection's ``conn_id`` (when
        non-empty) so the reply reaches only the window that asked —
        one window refreshing its model picker must not repaint
        another window's picker or change its selected model.

        A list nobody's connection asked for is the owner's pages'
        alone: it holds the keys of the machine's custom models
        (:meth:`_offered_models`), and a guest's page asks for its own.

        Args:
            conn_id: Requesting connection id (``""`` for direct callers).
            generation: The ``getModels`` command's generation, echoed
                by the reply when non-zero.
        """
        from kiss.core import user_context

        models_list, selected = self._refresh_default_model()
        usage = {} if user_context.current() else _load_model_usage()
        for entry in models_list:
            entry["uses"], entry["last"] = usage.get(entry["name"], (0, 0))

        event: dict[str, Any] = {
            "type": "models",
            "models": models_list,
            "selected": selected,
        }
        if generation:
            event["generation"] = generation
        if conn_id:
            self._broadcast_to_conn(event, conn_id)
        else:
            self.printer.broadcast_to_user("", event)

    def _get_running_task_ids(self) -> set[str]:
        """Return the set of task_history row ids with alive worker threads.

        Scans the agent-state registry and collects the task id of
        every state whose ``task_thread`` is still alive.  Acquires
        ``_state_lock`` internally (re-entrant, so safe to call with
        it already held).

        Returns:
            Set of ``task_history.id`` values that are currently running.
        """
        running: set[str] = set()
        with self._state_lock:
            for state in agent_state.agent_states.values():
                # thread_alive() (C-R4) additionally counts a created-
                # but-not-yet-started worker as running: between
                # ``_cmd_run`` installing the thread and the worker
                # starting, the task is real and its live metrics
                # should already win over the persisted row.
                if state.thread_alive():
                    running.add(state.task_id)
        return running

    def _get_running_chat_ids(self) -> set[str]:
        """Return the ids of the chats that have a task of their own running.

        These are the chats a tab asked to show a finished task of is
        attached to the live run of instead (the chat pass of
        :meth:`_attach_viewer_to_running_chat`, same predicate), so a
        sub-agent's run does not make its chat one.  Acquires
        ``_state_lock`` internally (re-entrant).

        Returns:
            Set of ``chat_id`` values with a live top-level task.
        """
        with self._state_lock:
            return {
                state.chat_id
                for state in agent_state.agent_states.values()
                if state.chat_id and not state.is_subagent and state.running()
            }

    def _overlay_live_metrics(
        self,
        session: dict[str, Any],
        task_id: str,
    ) -> None:
        """Replace persisted metrics with live agent data for a running task.

        Looks up *task_id* in the agent-state registry and overwrites
        the ``tokens``, ``cost``, and ``steps`` fields in *session*
        with current values from the running agent, including the
        in-progress executor's ``step_count``, and sets
        ``awaiting_answer`` when the task is blocked on an
        ``ask_user_question`` (the History panel then shows a ``?``
        instead of the running spinner).  Acquires ``_state_lock``
        internally (re-entrant, so safe to call with it already held).

        The usage triple is read through ONE
        :func:`~kiss.agents.sorcar.sorcar_agent._live_agent_usage` call
        (the banked ledger via ``usage_snapshot()`` on a
        ``RelentlessAgent`` plus the in-flight executor session, each a
        coherent snapshot): three separate property reads each sum the
        append-only usage ledger afresh, and a concurrent attribution
        between two of those reads shows the monitor an impossible mix
        (e.g. the old cost with the new tokens/steps).  The executor's
        spend is included for all three fields, so the History row of a
        running task shows the same figure as its chat header rather
        than only the previous sessions' banked total.

        Args:
            session: The history session dict to update in place.
            task_id: The ``task_history.id`` of the running task.
        """
        from kiss.agents.sorcar.sorcar_agent import _live_agent_usage

        # Read the same estimate as Task Progress, without triggering a
        # run: the finish, its range and the instant they count from,
        # by which the row ages it. Missing means pending; zero means
        # the answer had no ETA.
        update = self.task_updates.kept(task_id)
        if update is not None and update.finished_at:
            reply = update.payload()
            for key in ("etaAt", "etaLowAt", "etaHighAt", "etaAskedAt"):
                session[key] = reply[key]
        with self._state_lock:
            state = agent_state.get(task_id)
            if state is None:
                return
            session["awaiting_answer"] = state.ask_pending()
            agent = state.agent
            if agent is None:
                return
            cost, tokens, steps = _live_agent_usage(agent)
            session["tokens"] = tokens
            session["cost"] = cost
            session["steps"] = steps or int(getattr(agent, "step_count", 0) or 0)
            mdl_live = getattr(agent, "model_name", "")
            if isinstance(mdl_live, str) and mdl_live:
                session["model"] = mdl_live
            session["is_parallel"] = state.use_parallel

    def _get_history(
        self,
        query: str | None,
        offset: int = 0,
        generation: int = 0,
        conn_id: str = "",
        tag: str = "",
        machine: str = "",
        work_dir: str = "",
        project: str = "",
        limit: int = 0,
        viewer: access.Viewer | None = None,
        scope: str = "",
    ) -> None:
        """Send conversation history with pagination support.

        ``viewer`` is who the page is for.  It holds the tasks that
        person may see, their own and what is shared with them, and so
        do the dates, the folders and the first tasks of chats that
        come with it; each row says whose its chat is and what the
        viewer may do with it (``access.row_marks``).  ``scope`` picks
        among those rows: ``"mine"`` the viewer's own chats,
        ``"shared"`` what others shared with them, ``""`` both.  The
        registered machines are the owner's: a guest's page holds what
        ran on this machine only.  Each machine is asked for the rows
        of the viewer and of ``scope``, as it is sent their commands
        (``machines.fetch_history``): it lists what they may see there
        and says on each row what they may do with it.  A row of a
        machine from before there were users says nothing: it is that
        machine's owner's, and so the viewer's own.  ``None`` (a caller
        that is no command) lists every row, unmarked, as before there
        were users.

        ``limit`` is how many rows the page holds: ``HISTORY_PAGE``
        when 0, and ``HISTORY_MAX_PAGE`` at most.  The CHATS panel asks
        for as many rows as fill it, and at a refresh for as many as it
        holds, in one request.  The reply echoes the number as
        ``limit``; a page of fewer rows is the last.

        ``tag`` (the history panel's tag dropdown) restricts the page to
        tasks carrying that classification tag; ``""`` means every task.

        ``machine`` (the panel's machine dropdown) picks whose tasks the
        page holds: ``""`` every registered machine's and this daemon's,
        ``LOCAL_MACHINE`` this daemon's only (what another daemon asks
        for), else the named remote machine's only.

        ``work_dir`` (the panel's WORKDIR dropdown) restricts the page
        to the tasks that ran in that exact directory.  The options
        the dropdown offers travel in the page-one reply as
        ``workDirs``: the same directories as the bottom strip's
        working-directory drop-down, see :meth:`_work_dir_options`
        (later pages of the same view carry no such field).  A
        directory is a path on this machine, so a set
        ``work_dir`` scopes the page to this daemon's rows and asks no
        remote machine.

        ``project`` (a project row of the panel being unfolded)
        restricts the page to the tasks of the chats in that project
        that ran on this machine (a row another machine's history
        brought reaches the panel in the pages of everything), in pages
        of ``limit`` rows (``HISTORY_PROJECT_PAGE`` when 0, and as many
        as asked for): a panel that has loaded several pages asks for
        all its rows again in one.  The reply echoes the project as
        ``project``.  A project of a registered machine is named with
        that machine as ``machine``: the page holds the machine's rows
        of it under the same search and tag
        (``machines.fetch_history``), none under a ``work_dir``, which
        is a folder of this machine.  A machine that cannot be
        asked is answered for with no rows and its ``error``: the panel
        keeps the rows it has.

        The reply is stamped with the requesting connection's
        ``conn_id`` (when non-empty) so it reaches only the browser
        tab that asked — one tab's history search must not repaint
        another tab's history panel.
        """
        running_task_ids = self._get_running_task_ids()
        guest = viewer is not None and not viewer.owner
        visible = _EVERY_ROW if viewer is None else access.visible_tasks_sql(viewer, scope)
        registered = [] if guest else load_machines()
        # The registered machine whose project the page is of, if any.
        host = next((m for m in registered if project and m.name == machine), None)
        own_only = machine == LOCAL_MACHINE or bool(work_dir) or bool(project) or guest
        remote_only = bool(machine) and not own_only
        if own_only:
            machines: list[Machine] = []
        elif remote_only:
            machines = [m for m in registered if m.name == machine]
        else:
            machines = registered
        # With remote machines in the page it is cut from the union of
        # every machine's rows (``merged_history``), which needs the
        # local rows before the page too, not just the page itself.
        if project:
            page_size = limit or HISTORY_PROJECT_PAGE
        else:
            page_size = min(limit or HISTORY_PAGE, HISTORY_MAX_PAGE)
        local_limit, local_offset = (offset + page_size, 0) if machines else (page_size, offset)
        entries = (
            []
            if remote_only or host is not None
            else _load_history(
                limit=local_limit,
                offset=local_offset,
                tag=tag,
                query=query or "",
                work_dir=work_dir,
                running_task_ids=running_task_ids,
                # This machine's own rows only: not the ones a history
                # sync copied in from the machine they ran on.
                own_only=own_only,
                project_id=project,
                visible=visible,
                visible_names=access.visible_chat_names_sql(viewer) if viewer and query else None,
            )
        )

        sessions = []
        for entry in entries:
            task = str(entry.get("task", ""))
            has_events = bool(entry.get("has_events", False))
            chat_id = str(entry.get("chat_id", "") or "")
            result = str(entry.get("result", "") or "")
            entry_id = _coerce_id(entry.get("id"))
            is_running = entry_id is not None and entry_id in running_task_ids
            # ``title`` is the row's task text, sent once and cut to
            # ``HISTORY_TITLE_CHARS``: the page shows its first lines,
            # the tooltip and the tab's task panel the rest.  (It used
            # to travel whole and twice, as ``preview`` too, which was
            # most of a CHATS page's bytes on a slow network;
            # ``main.js`` reads ``title`` first.)
            session: dict[str, Any] = {
                "id": chat_id,
                "task_id": entry_id,
                "title": _clip_text(task, HISTORY_TITLE_CHARS, "this row"),
                "timestamp": _safe_seconds(entry.get("timestamp", 0)),
                "has_events": has_events,
                "failed": (_is_failed_result(result, entry.get("success")) and not is_running),
                "is_running": is_running,
                "awaiting_answer": False,
                "tokens": 0,
                "cost": 0.0,
                "steps": 0,
                "is_favorite": False,
                # The task's own pin; its chat's is ``chat_is_pinned``.
                "is_pinned": bool(entry.get("is_pinned")),
                "work_dir": "",
                "model": "",
                "is_parallel": False,
                # Chats hides tasks started by the scheduler, an agent
                # or another program rather than by a user, and their
                # sub-tasks, unless its Cron chip is on.
                "is_cron": False,
                "startTs": _safe_start_ms(entry.get("timestamp", 0)),
                "endTs": 0,
                # The host the task ran on when a history sync copied
                # the row in; label_synced_rows turns it into the row's
                # machine.
                "origin": str(entry.get("machine") or ""),
                # The user whose command started the task (the e-mail
                # address of that sign-in), "" when nobody was signed in.
                "user": str(entry.get("user") or ""),
            }
            if entry.get("archived"):
                # A match of a search that lies in the archive of the history
                # (``history_archive``): the row says so, and the command that
                # opens it brings its chat back (``_bring_back_named``).
                session["archived"] = True
            extra_obj = _extra_dict(entry.get("extra"))
            if extra_obj:
                # ``OverflowError`` must be caught alongside the
                # usual coercion errors: Python's JSON parser
                # accepts ``Infinity``/huge numbers in hand-edited
                # ``extra`` payloads and one corrupt row must not
                # abort the entire history response (S3-13/R7).
                for key, convert, default in (
                    ("tokens", int, 0),
                    ("cost", float, 0.0),
                    ("steps", int, 0),
                    ("max_budget", float, 0.0),
                ):
                    try:
                        session[key] = convert(extra_obj.get(key, default) or default)
                    except (TypeError, ValueError, OverflowError):
                        session[key] = default
                try:
                    session["endTs"] = int(extra_obj.get("endTs", 0) or 0)
                except (TypeError, ValueError, OverflowError):
                    session["endTs"] = 0
                session["is_favorite"] = bool(extra_obj.get("is_favorite", False))
                wd_raw = extra_obj.get("work_dir", "")
                if isinstance(wd_raw, str):
                    session["work_dir"] = wd_raw
                mdl_raw = extra_obj.get("model", "")
                if isinstance(mdl_raw, str):
                    session["model"] = mdl_raw
                session["is_parallel"] = bool(extra_obj.get("is_parallel", False))
                session["is_cron"] = bool(extra_obj.get("is_cron", False))
                for key in ("tags", "sea"):
                    raw = extra_obj.get(key, "")
                    session[key] = raw if isinstance(raw, str) else ""
                start_ts = _start_ts_from_extra(extra_obj)
                if start_ts:
                    session["startTs"] = start_ts
            if session.get("is_running") and entry_id is not None:
                self._overlay_live_metrics(session, entry_id)
            sessions.append(session)
        # The chat-panel headers in the History sidebar show each chat's
        # summary (``chat_summaries``, once a task has finished) or else
        # its FIRST task, which may be older than any row on this page,
        # the launch time of its LATEST task and the star and the pin
        # the user gave the chat (all ``chat_summaries``).
        chat_ids = [str(s["id"]) for s in sessions]
        first_tasks = _chat_first_tasks(chat_ids, visible)
        summaries = _chat_summaries(chat_ids)
        live_rows = [s for s in sessions if not s.get("archived")]
        archived_rows = [s for s in sessions if s.get("archived")]
        modes: dict[str, str] = {}
        if viewer is not None:
            access.row_marks(viewer, live_rows)
            modes = access.chat_modes(viewer, {str(s["id"]) for s in live_rows})
        if archived_rows:
            # The same reads, on the archive, for the chats that lie there: what a
            # row says of its chat and of who may do what with it is in their rows.
            archived_chats = [str(s["id"]) for s in archived_rows]
            try:
                with history_archive.archive_view():
                    first_tasks.update(_chat_first_tasks(archived_chats, visible))
                    summaries.update(_chat_summaries(archived_chats))
                    if viewer is not None:
                        access.row_marks(viewer, archived_rows)
                        modes.update(access.chat_modes(viewer, set(archived_chats)))
            except sqlite3.Error:
                # Not reached by a test: the archive was read a moment ago, to find these rows.
                logger.warning("could not read the archived chats of a search", exc_info=True)
                sessions = live_rows
        # A click on a finished task of a chat that is running opens the
        # chat on its running task; that task's row may not be on this
        # page (a search lists the tasks that match), so each row says
        # it for its chat.
        running_chat_ids = self._get_running_chat_ids()
        if viewer is not None:
            # Somebody shown single tasks of a chat is not shown what is
            # about the chat as a whole: its summary, its latest task,
            # that one of its tasks is running.
            summaries = {c: s for c, s in summaries.items() if modes.get(c)}
            running_chat_ids = {c for c in running_chat_ids if modes.get(c)}
        for session in sessions:
            chat_id = str(session["id"])
            session["chat_running"] = chat_id in running_chat_ids
            session["chat_first_task"] = first_tasks.get(chat_id, "")
            summary = summaries.get(chat_id, {})
            session["chat_summary"] = summary.get("summary", "")
            session["chat_last_launched"] = summary.get("last_launched", 0)
            session["chat_last_finished"] = summary.get("last_finished", 0)
            session["chat_is_favorite"] = summary.get("is_favorite", False)
            session["chat_is_pinned"] = summary.get("is_pinned", False)
        # A search lists the matches in the archive too, older than every live task:
        # the page hides a row dated outside the range it is sent.
        min_ts, max_ts = (
            (None, None) if remote_only else _history_date_range(visible, archived=bool(query))
        )
        failure = ""
        if (host is not None or machines or remote_only) and self.history_fanout_started:
            # From here the page waits for other machines: a ``ready`` that
            # holds its replies back for this machine's rows goes on
            # (``ServerApi.await_own_history``).
            self.history_fanout_started(conn_id)
        if host is not None:
            # The rows of a project of that machine, asked of it alone:
            # no page of this daemon's to cut them into.
            try:
                if not work_dir:
                    sessions = fetch_history(
                        host, query or "", tag, page_size,
                        "" if viewer is None else viewer.user, scope, project, offset,
                    ).rows
            except MachineError as exc:
                failure = str(exc)
            if viewer is not None:
                sessions = [{**_OWN_ROW_MARKS, **row} for row in sessions]
        elif machines or remote_only:
            page = merged_history(
                HistoryPage(sessions, min_ts, max_ts),
                machines,
                query or "",
                tag,
                offset,
                page_size,
                late=self._notify_history_changed,
                user="" if viewer is None else viewer.user,
                scope=scope,
            )
            sessions, min_ts, max_ts = page.rows, page.date_min, page.date_max
            if viewer is not None:
                # A machine from before there were users does not mark its
                # rows: they are its owner's, and so the viewer's own.
                sessions = [{**_OWN_ROW_MARKS, **row} for row in sessions]
        # After the merge, which may have asked the machines their host
        # names (note_host) and keeps the local copy of a task both
        # this daemon and the machine it ran on have.
        label_synced_rows(sessions, registered)
        event: dict[str, Any] = {
            "type": "history",
            "sessions": sessions,
            "offset": offset,
            "limit": page_size,
            "generation": generation,
            "dateRange": {"min": min_ts, "max": max_ts},
            "machines": [m.name for m in registered],
            # What the CHATS panel calls each registered machine: its
            # own host name when it was registered by its address.
            "machineLabels": {m.name: machine_label(m) for m in registered},
            # The machine's name is its owner's to know, like the machines
            # registered here: a guest's page calls it "this machine".
            "localMachine": "" if guest else local_machine_name(),
        }
        if project:
            event["project"] = project
        if failure:
            event["error"] = failure
        # The WORKDIR dropdown's options, sent with page one of a view
        # only; the later pages of a scroll change nothing.
        if offset == 0:
            event["workDirs"] = self._work_dir_options(viewer, scope)
            # Every page-one refresh, whatever its machine filter, and
            # another daemon's query too (so a machine in the middle of
            # a nested dispatch catches up its own remote sub-agents):
            # the moment the late spend of sub-agents run on the
            # machines is charged to their parents here.
            start_remote_usage_sync(self.printer, registered)
        self._broadcast_to_conn(event, conn_id)

    def _notify_history_changed(self) -> None:
        """Refresh Chats after a task estimate or a late reply from another machine."""
        self.printer.broadcast({"type": "tasks_updated"})

    def _work_dir_options(
        self, viewer: access.Viewer | None = None, scope: str = "",
    ) -> list[str]:
        """Return the directories the history panel's WORKDIR filter offers.

        The same list as the bottom strip's working-directory drop-down:
        every directory adopted before (``config.json``
        ``recent_work_dirs``, :func:`kiss.core.user_config.recent_work_dirs`),
        most recently adopted first.  Directories that no longer exist
        are left out.  The daemon's current working directory is added
        at the front when it is not already listed (never recorded, or
        no longer existing): it is the one in use.  The directories the
        history merely ran in (sub-agent worktrees, cron run
        directories) are not offered: a filter on those would be noise.

        Those are the owner's.  A guest is offered their own: their
        work folder, then the folders the tasks the page lists ran in
        (those of *scope* among the tasks they may see), the most
        recently used first.  What others shared (*scope*
        ``"shared"``) ran in the folders of others: anybody is then
        offered the folders those tasks ran in, and no folder of their
        own.

        Args:
            viewer: Who the list is for; ``None`` is the owner.
            scope: Which of the viewer's rows the page lists
                (:meth:`_get_history`).
        """
        from kiss.core.user_config import recent_work_dirs

        if viewer is not None and (scope == "shared" or not viewer.owner):
            # (A guest without an address may see no task, and has no folder.)
            ran_in = _history_work_dirs(access.visible_tasks_sql(viewer, scope))
            if scope == "shared" or not viewer.user:
                return ran_in
            work = str(user_store.context(viewer.user).home / "work")
            return list(dict.fromkeys([work, *ran_in]))
        paths = [str(entry["path"]) for entry in recent_work_dirs()]
        current = self.work_dir
        listed = {os.path.normpath(p) for p in paths}
        if current and os.path.normpath(current) not in listed:
            paths.insert(0, current)
        return paths

    def _get_input_history(
        self, conn_id: str = "", since: float = 0.0, viewer: access.Viewer | None = None,
    ) -> None:
        """Send deduplicated composer texts for arrow-key cycling.

        Loads the persisted history — the tasks stored in
        ``history.db`` plus the messages typed into a running task
        (``steer_inputs``), the most recent distinct texts no longer
        than ``INPUT_HISTORY_TEXT_CHARS`` — so ArrowUp can traverse
        each text the user typed.  Stamped with the
        requesting connection's ``conn_id`` (when non-empty) so the
        reply reaches only the window that asked.  With a *viewer* the
        texts are the ones that person typed, whoever they shared the
        chat with.

        The reply's ``newest`` is the time of the most recent use among
        the texts sent; a page that passes it back as *since* (the
        page's ``tasks_updated`` refresh, its ``ready`` after a
        reconnect) gets only the texts used after it, with ``since``
        echoed so it merges them on top of the list it holds instead
        of replacing it: the whole list is hundreds of kilobytes on a
        slow network and used to travel at every task start or finish.
        A delta cannot name a prompt a deleted task or chat took with
        it, so a page whose list predates the last deletion of a prompt
        of the viewer's own (``_input_history_cuts``) gets the whole
        list again, and ``newest`` never falls before that deletion.
        The deletions of what other people typed change nothing in
        the reply: neither that one happened nor when is the viewer's
        to learn.  The cut is read
        once, before the database read: a deletion landing during the
        read advances it, and a reply that still lists the deleted
        prompt must not advertise that newer cut as its watermark, or
        the page's refresh on the deletion's ``tasks_updated`` would be
        an empty delta that cannot drop the prompt (audit 2026-11-01).

        Args:
            conn_id: Requesting connection id (``""`` for direct callers).
            since: The ``newest`` of the reply the client holds;
                ``0`` for the whole list.
            viewer: Whose texts; ``None`` (a caller that is no command)
                for everybody's.
        """
        cut = max(
            (
                at for user, at in self._input_history_cuts
                if viewer is None or viewer.owns(user)
            ),
            default=0.0,
        )
        if since < cut:
            since = 0.0
        own = _EVERY_ROW if viewer is None else access.own_rows_sql(viewer)
        texts = _load_input_texts(since=since, own=own)
        tasks = list(dict.fromkeys(t for raw, _used in texts if (t := raw.strip())))
        newest = max((used for _raw, used in texts), default=0.0)
        event: dict[str, Any] = {
            "type": "inputHistory", "tasks": tasks,
            "newest": max(newest, since, cut),
        }
        if since > 0:
            event["since"] = since
        self._broadcast_to_conn(event, conn_id)

    def _close_tab(self, tab_id: str, ack: str = "", run_token: str = "") -> None:
        """Close a tab: remove it from the registry and drop its state.

        A page sends ``closeTab`` for a chat's own tab only.  A
        sub-agent's tab is not a page's to close: the daemon ends it
        when the sub-agent ends (:meth:`_end_subagent_view_locked`).

        The tab's state is marked ``frontend_closed`` BEFORE the
        registry removal (``_drop_tab_state`` marks it again while
        deciding busy/teardown).  Ordering matters: a concurrent
        ``_cmd_run`` publishing this tab re-checks the flag right
        after its ``_registry_update_tab(..., create=True)`` and
        undoes the recreate when the flag is up.  Mark-then-remove
        here plus recreate-then-recheck there makes every
        interleaving converge on "tab closed" — with the old
        remove-then-mark order a run could recreate the tab after the
        removal yet re-check before the mark, leaving the registry
        showing a tab whose backend state the deferred disposal later
        retired (gpt-5.6-sol review, finding 4).

        A command with an ``ack`` is decided once, by the registry and
        with the removal (:meth:`TabRegistry.close_tab_once`): one a
        page sent before and never saw the answer of (its connection
        was lost) is answered again and closes nothing, marks nothing,
        as another surface may have opened the tab again since.

        Args:
            tab_id: The frontend tab identifier to close.
            ack: The ``ack`` token of the ``closeTab`` command this
                answers (``""`` for none), echoed by the snapshot
                that omits the tab; a close that found the tab absent
                publishes nothing, and the client's shield lifts on
                the next snapshot's omission anyway.
            run_token: When non-empty, the close is an API client's own
                (``daemon_client.run`` closes its ``api-…`` tab once its
                run is over) and names that run by its token
                (``AgentState.client_run_token``): it closes nothing
                once another run was started in the tab, whose tab it
                is now, as a late ``stop`` stops no newer run
                (:meth:`_signal_stop`).  Checked in the lock section
                that marks the state and removes the tab: a run is
                admitted under that lock, so one started in the tab
                after the check publishes the tab anew, inherits no
                mark (``AgentState.closed_by_run``) and is left alone
                by the cleanup.  A page's close names no run: it
                asks the registry with the lock free, as every tab's
                commands take the lock, a Stop included, and none of
                them waits for the registry's file.  A run's close
                leaves the write of the file for after the lock
                section (:meth:`TabRegistry.flush`).
        """
        removal_token: int | None = None
        replayed = bool(ack) and self.tab_registry.close_decided(tab_id, ack)
        with self._state_lock:
            state = agent_state.find_by_tab(tab_id)
            if run_token and state is not None and state.client_run_token != run_token:
                return
            if state is not None and not replayed:
                state.frontend_closed = True
                state.closed_by_run = bool(run_token)
            if run_token:
                removal_token = self.tab_registry.close_tab(tab_id, save=False)
        if run_token:
            self.tab_registry.flush()
        elif not ack:
            removal_token = self.tab_registry.close_tab(tab_id)
        elif not replayed:
            # None too when the same command, delivered twice, got there first.
            removal_token = self.tab_registry.close_tab_once(tab_id, ack)
        if removal_token is None or removal_token:
            self._broadcast_tabs_state(ack)
        if removal_token is None:
            return
        # The removal token lets the cleanup tail stand down when a
        # later publication (a concurrent ``resumeSession`` reopen)
        # has legitimately taken the tab over.  A close that found the
        # tab ABSENT (a token-0 duplicate close) reads the publication
        # clock instead, so a reopen republishing the tab after this
        # close observed it gone makes the tail stand down too — the
        # stale duplicate used to run unconditionally and re-marked
        # the reopened state ``frontend_closed`` / tore down the
        # re-subscribed viewer.  A publication landing between the
        # ``close_tab`` above and this clock read can stamp a
        # generation at or below the reading; ``reopened_since``
        # closes that gap by also treating a registry row that names
        # a chat as a reopen (such a row after an absent-close is
        # always a later republication).  A tab that was never
        # published (sub-agent tabs) has generation 0 and is never
        # present, so those are still dropped unconditionally.
        self._drop_tab_state(
            tab_id,
            removal_token=removal_token or self.tab_registry.clock(),
            run_token=run_token,
        )

    def _close_tab_if_generation(self, tab_id: str, generation: int) -> None:
        """Close *tab_id* as :meth:`_close_tab` does, unless a newer publication owns it.

        The conditional twin of :meth:`_close_tab` for a close decided
        earlier than it runs: a remote chat's tab displaced by another
        tab of the chat (:meth:`kiss.server.remote_tabs.RemoteTabs._close_displaced`)
        is closed only after its stream's end, which can wait on a
        socket's close handshake, and another surface can resume a
        chat into the tab meanwhile.  That resume's publication owns
        the tab now (it re-stamped the registry entry): the removal
        (:meth:`TabRegistry.close_tab_if_generation`) and the
        ``frontend_closed`` mark are one ``_state_lock`` section, so
        the close lands wholly before or wholly after the newer
        owner's commit, and *generation* is the cleanup's removal token
        (every later publication stamps a larger one).

        Args:
            tab_id: The frontend tab identifier to close.
            generation: The publication token the caller owns: the
                registry entry's generation when the close was decided.
        """
        with self._state_lock:
            if not self.tab_registry.close_tab_if_generation(tab_id, generation, save=False):
                return
            state = agent_state.find_by_tab(tab_id)
            if state is not None:
                state.frontend_closed = True
        self.tab_registry.flush()  # with the lock free (:meth:`TabRegistry.pick`)
        self._broadcast_tabs_state()
        self._drop_tab_state(tab_id, removal_token=generation)

    def _commit_replay_publication(
        self,
        tab_id: str,
        chat_id: str,
        publication: int,
        source: AgentState | None,
        fallback_publication: int = 0,
        task_id: str | None = None,
        admissions: int = 0,
    ) -> None:
        """Commit a replay's view of *tab_id* iff *publication* still owns the tab.

        ``_replay_session`` reads the run to show, publishes the
        reopened tab, and binds the tab here: its subscriptions,
        ``frontend_closed``, the chat view ``_tab_chat_views`` and the
        task pin ``_tab_opened_task_ids``.  The three steps share no
        lock, and the tab can change hands between them: a close
        removes the replay's publication (committing anyway left the
        registry saying "closed" and the backend "open", review
        finding 1), a newer replay publishes the tab, a run is started
        in it, a page opens it.

        One rule covers them all.  Until this commit the replay has
        changed nothing of the tab
        (:meth:`_attach_viewer_to_running_chat`, *publishing*), and the
        commit is ONE ``_state_lock`` section that first asks the
        registry whether the replay's publication still owns the tab:
        the row exists and *publication* is its generation.  The
        question is one observation of the registry
        (:meth:`TabRegistry.owns_row`), as a page's close drops the
        row without ``_state_lock`` and so inside this section: asked
        in two steps, for the row and then for a newer publication of
        it, a removal between them had the commit bind the closed tab,
        even one a run had published since the replay
        (gpt-6.3-astra-max round-4 review).  A removal after the
        observation is the close of the tab as bound here: its cleanup
        (:meth:`_drop_tab_state`) takes ``_state_lock`` after this
        section.  When the publication no longer owns the tab, the
        commit stands down and there is nothing to undo: the tab is as
        its owner has it (a close left it closed, a newer replay
        commits for itself, a run started in it binds it in
        ``_announce_run_locked``).  When it does, the whole viewer
        binding is made here (audit V5 F1): the tab's
        subscriptions to anything else are dropped (those of the view
        it had, of a replay this one supersedes), it is subscribed to
        the winning *source* and told that run's worktree, and the
        view and the pin are set.  Neither a live frame nor the
        worktree reaches a surface before the binding they belong to
        (A18-2), and no tab is left subscribed to a run of a chat its
        view does not name.  Lock order: ``STATE_LOCK`` → registry
        leaf lock / printer locks, the established edges.

        A tab the registry could not admit (``publication == 0``: the
        registry is at capacity) has no row, so the row-based checks
        cannot qualify it — yet a token-0 close can complete in the
        same window and its cleanup must not be overwritten
        (gpt-5.6-sol round-2 review, finding 1).  Such a commit is
        qualified by *fallback_publication* instead: the rowless token
        ``_replay_session`` stamped via
        :meth:`TabRegistry.stamp_unregistered` BEFORE attempting the
        row publication.  The token-0 close's cleanup tail retires the
        stamp (:meth:`TabRegistry.retire_unregistered`) in the same
        ``_state_lock`` section as its other teardown, so the commit's
        equality check (``generation(tab_id) == fallback_publication``)
        fails exactly when a close (or any newer publication) landed
        after the stamp — a closed tab stays closed, with no chat-view
        or subscription recreation.

        A run of the chat admitted since the attach
        (:meth:`_admitted_since_locked`) and still on is the winning
        source: the tab's subscription to it, which the run's worker
        installed, is kept, and dropped here it cut the tab off its
        own run.  The replay's tail then shows that run, or the row of
        one already over (``_replay_session``).  A *source* its script
        took off the chat since the attach is not bound either: the
        tab was subscribed to a run of another chat than its view's,
        and told that a chat which runs nothing was running.

        Args:
            tab_id: The reopened frontend tab.
            chat_id: The chat the tab was rebound to.
            publication: The generation token the replay's own
                ``_registry_update_tab`` returned.  ``0`` means nothing
                was published (the registry is at capacity); the commit
                is then qualified by *fallback_publication*.
            source: The still-running state the attach resolved for
                the tab to view, or ``None`` when the chat has no live
                task.
            fallback_publication: The rowless publication token stamped
                before the row publication was attempted, or ``0`` when
                none could be stamped (the commit then stands down on
                the capacity path).
            task_id: The task the replay selected (``""``/``None``:
                the chat's latest), pinned on the tab by this commit.
            admissions: The runs of *chat_id* admitted when the replay
                attached (``agent_state.chat_admissions``).
        """
        with self._state_lock:
            if publication > 0:
                superseded = not self.tab_registry.owns_row(tab_id, publication)
            else:
                if fallback_publication <= 0:
                    return
                # A token-0 close retired the stamp, or a newer
                # publication superseded it.
                superseded = self.tab_registry.generation(tab_id) != fallback_publication
            if superseded:
                # This stale commit owns nothing, and the replay has
                # changed nothing of the tab: it is its owner's.
                return
            if self._admitted_since_locked(chat_id, source, admissions):
                # The tail does the replay again for the chat as it is
                # (``_past_its_attach_locked``): until then the tab
                # follows the run it would be attached to now, if any.
                source = self._chat_run_for_tab_locked(chat_id, tab_id)
            self._printer_cleanup_tab(tab_id, source.task_id if source is not None else "")
            if source is not None and source.running():
                # What the run's watchers are sent by name is the tab's
                # from this subscription on: it catches up the model
                # picked before it, and one picked after it is sent
                # once.
                self.printer.subscribe_tab(source.task_id, tab_id)
                locked_call(
                    self.printer.delivery_lock, self._emit_running_worktree, source, tab_id,
                )
            state = agent_state.find_by_tab(tab_id)
            if state is not None:
                state.frontend_closed = False
            self._tab_chat_views[tab_id] = chat_id
            if task_id:
                self._tab_opened_task_ids[tab_id] = str(task_id)
            else:
                self._tab_opened_task_ids.pop(tab_id, None)

    def _tab_view_locked(self, tab_id: str) -> tuple[str, str]:
        """Under ``_state_lock``: the chat view and task pin of *tab_id* (``""`` when none)."""
        return self._tab_chat_views.get(tab_id, ""), self._tab_opened_task_ids.get(tab_id, "")

    def _shown_view_locked(self, tab_id: str) -> tuple[str, str]:
        """Under ``_state_lock``: the chat and task *tab_id* shows on every surface.

        The registry row when the registry lists the tab (what a
        client's ``ready`` resumes, and what a restart restores before
        any pin exists), else the chat the tab's own run or chat view
        names (:meth:`_tab_chat_id_locked`; a tab the registry could
        not admit, see :meth:`_commit_replay_publication`) and its task
        pin; a closed tab has neither (``("", "")``), whether or not its
        own run goes on (``frontend_closed``, which keeps the state and
        its chat registered until the run ends).
        """
        for tab, chat, task in self.tab_registry.bound_tabs():
            if tab == tab_id:
                return chat, task
        state = agent_state.find_by_tab(tab_id)
        if state is not None and state.frontend_closed:
            return "", ""
        return self._tab_chat_id_locked(tab_id), self._tab_opened_task_ids.get(tab_id, "")

    def _tab_bound_to(self, tab_id: str, chat_id: str, task_id: str = "") -> bool:
        """Return whether *tab_id*'s backend view is still *chat_id* / *task_id*.

        Must be called with ``_state_lock`` held.  Qualifies the tail of a
        replay (its status, transcript and attach finalization) after
        its publication: two surfaces can resume different chats into
        the same shared tab at once, and the replay that published
        first may deliver its transcript last, leaving every client
        showing a chat the registry and ``_tab_chat_views`` no longer
        bind to the tab (audit 2026-11-01).  The binding is committed
        under ``_state_lock`` (:meth:`_commit_replay_publication`),
        the status helpers check it under the same lock and the
        transcript after its FIFO send reservation, so a later
        publication's own frames always land after this replay's.  A
        tab closed meanwhile has no view and gets no transcript either.
        Two connections resuming the SAME chat (reconnects) keep each
        other's replays: the binding does not change.

        The selected task is part of the view (audit V5 F2): two
        replays of one chat into the same tab, each pinned to a
        different task of it, supersede each other like two chats do,
        so the older task's transcript cannot overwrite the task the
        registry pins the tab to.  The pin (``_tab_opened_task_ids``)
        is committed with the chat view.

        Args:
            tab_id: The frontend tab the replay published.
            chat_id: The chat that replay bound to it.
            task_id: The task that replay pinned (``""``: the chat's
                latest task).
        """
        return self._tab_view_locked(tab_id) == (chat_id, task_id)

    def _subagent_view_kept_locked(self, tab_id: str, task_id: str) -> bool:
        """Under ``_state_lock``: whether no other replay's view owns *tab_id*.

        The fence of a sub-agent replay's announcement and of the
        ``subagentDone`` standing in for it once the sub-agent is over
        (:meth:`_announce_or_end_subagent_tab`), looser than :meth:`_tab_bound_to`:
        the replay installed its view at its attach — no chat view,
        the tab pinned to *task_id* — and loses the tab to a chat
        takeover committing a chat view
        (:meth:`_commit_replay_publication`) or to a replay pinning
        another task since (audit V4 F1, F2).  A close, which drops
        the pin with the rest of the tab's state
        (:meth:`_finish_tab_teardown_locked`), owns nothing: the
        replay that follows it wins and pins the tab again (conc1018
        H1-F1).  An empty *task_id* (a recovery, which describes no
        view) is not fenced.

        Args:
            tab_id: The sub-agent's tab.
            task_id: The task the replay pinned (``""``: unfenced).
        """
        if not task_id:
            return True
        chat, pin = self._tab_view_locked(tab_id)
        return not chat and pin in ("", task_id)

    def _end_subagent_view_locked(
        self, tab_id: str, task_id: str, scope: dict[str, Any],
    ) -> bool:
        """Under ``_state_lock``: tell *tab_id* that sub-agent *task_id* is over and forget the tab.

        The one end of a tab's view of a sub-agent, for a tab that still
        shows it (:meth:`_subagent_view_kept_locked`; a tab a chat was
        resumed into is told nothing and keeps everything).
        ``subagentDone`` closes the tab on the pages, and what the
        daemon holds for the tab (its task pin, its fan-out
        subscription) goes in the same step: a sub-agent's tab is the
        daemon's to open and to end, and no page reports that it
        closed one.  Only the pin goes for a tab that is more than a
        view: one the registry lists
        (:meth:`TabRegistry.finalize_removal` stands down) and one with
        a run of its own, whose close releases the rest.

        The end goes to every connection while the tab is still a
        fan-out viewer of the task, whatever *scope* says: the
        subscription is the daemon's record that pages hold the tab,
        and nothing would tell them once it is dropped.

        Args:
            tab_id: The tab showing the sub-agent.
            task_id: The sub-agent's task (``""``, the by-name answer
                for a run that has no row yet: not fenced).
            scope: The ``connId`` / ``replayId`` of the replay the end
                answers; empty for every connection.

        Returns:
            Whether the tab was told.
        """
        if not self._subagent_view_kept_locked(tab_id, task_id):
            return False
        if task_id in self.printer.tasks_for_tab(tab_id):
            scope = {}
        self.printer.broadcast({**_subagent_done_event(tab_id, task_id), **scope})
        self._tab_opened_task_ids.pop(tab_id, None)
        if agent_state.find_by_tab(tab_id) is None:
            self._finish_tab_teardown_locked(tab_id, None, self.tab_registry.clock(), False)
        return True

    def _end_watching_tab_locked(self, tab_id: str, task_id: str, model: str) -> None:
        """Under ``_state_lock``: the live end of sub-agent *task_id* for the tab *tab_id*.

        A tab that still shows the sub-agent is ended
        (:meth:`_end_subagent_view_locked`).  One that does not but
        still watches the sub-agent's task is more than a view of it
        (the own tab of a multi-task dispatch, a chat's tab opened on
        the task): it is told and keeps its state.  Any other tab was
        taken by another replay since the ending thread sampled the
        tabs watching it (a takeover replaces the tab's subscriptions
        under this lock, :meth:`_attach_viewer_to_running_chat`): it is
        told nothing, or the pages would close what it shows now.

        A tab that was told gets its model picker back in the same
        hold: restored after it, the picker of a tab taken over in
        between would lose the model the task it shows now picked.
        """
        if not self._end_subagent_view_locked(tab_id, task_id, {}):
            if task_id not in self.printer.tasks_for_tab(tab_id):
                return
            self.printer.broadcast(_subagent_done_event(tab_id, task_id))
        if model:
            self.printer.restore_model_pick(model, tab_id)

    def _end_subagent_view(self, tab_id: str, task_id: str, model: str) -> None:
        """The printer's ``end_subagent_view``, called from the ending sub-agent's thread.

        Args:
            tab_id: A tab a page can hold for the sub-agent.
            task_id: The sub-agent's task.
            model: The model the sub-agent was launched with, handed
                back to the picker of a tab that was told and keeps its
                state (``""``: none).
        """
        locked_call(self._state_lock, self._end_watching_tab_locked, tab_id, task_id, model)

    def _walk_kept_locked(
        self, root: tuple[str, str, str] | None, lineage: tuple[tuple[str, str], ...],
    ) -> bool:
        """Under ``_state_lock``: whether a descendant walk still owns the tabs of its path.

        The fence of what :meth:`_open_persisted_subagent_tabs` opens
        and fills (audit V5 F1, F2).  *root* is the ``(tab_id, chat_id,
        task_id)`` view the replay the walk belongs to gave its tab
        (:meth:`_tab_bound_to`; ``None`` when that replay is unfenced)
        and *lineage* the ``(tab_id, task_id)`` of each sub-agent tab
        below it, down to the child a frame is about
        (:meth:`_subagent_view_kept_locked`).  A replay of another chat
        or task into any of them since owns that tab, and what the
        page shows below it.
        """
        return (root is None or self._tab_bound_to(*root)) and all(
            self._subagent_view_kept_locked(tab, task) for tab, task in lineage
        )

    def _publish_replay_reopen(
        self,
        tab_id: str,
        chat_id: str,
        task_id: str | None,
        source: AgentState | None,
        admissions: int,
        *,
        title: str | None = None,
    ) -> None:
        """Stamp, publish and commit a tab reopened by ``_replay_session``.

        The rowless token is stamped BEFORE the row publication: if the
        registry is at capacity (publication 0, no row), the commit is
        qualified by this token instead, which a racing token-0 close
        retires (round-2 finding 1).  It is stamped under
        ``_state_lock`` so it is totally ordered against every close
        teardown's single destructive ``_state_lock`` section — it can
        no longer land between a teardown's ownership check and its
        cleanup (gpt-5.6-sol round-6 review, finding 1).

        Args:
            tab_id: The reopened frontend tab.
            chat_id: The chat the tab is bound to.
            task_id: The task to record on the registry row (falsy
                values publish an empty task id).
            source: The live state the viewer should subscribe to, if any.
            admissions: The runs of *chat_id* admitted when the replay
                attached (``agent_state.chat_admissions``).
            title: New row title, or ``None`` to keep the current one.
        """
        with self._state_lock:
            fallback = self.tab_registry.stamp_unregistered(tab_id)
            if self._admitted_since_locked(chat_id, source, admissions):
                # The tab shows that run, or its row once it is over,
                # by now, and a run titles its tab (``_cmd_run``):
                # *title* is the task before it.
                title = None
        publication = self._registry_update_tab(
            tab_id,
            chat_id=chat_id,
            title=title,
            task_id=str(task_id) if task_id else "",
            create=True,
        )
        self._commit_replay_publication(
            tab_id,
            chat_id,
            publication,
            source,
            fallback_publication=fallback,
            task_id=task_id,
            admissions=admissions,
        )

    def _drop_tab_state(
        self,
        tab_id: str,
        removal_token: int | None = None,
        run_token: str = "",
    ) -> None:
        """Clean up all backend state for a tab no longer shown.

        Shared by :meth:`_close_tab` and the chat-bind displacement
        path in :meth:`_registry_update_tab` (the one-tab-per-chat
        invariant removes the previously bound tab from the registry;
        its backend state is released here).

        *removal_token* carries the registry removal's identity: this
        cleanup runs OUTSIDE the registry lock, so a later publication
        (a ``resumeSession`` reopen, a chat takeover re-binding the
        same id) can land in between and legitimately own the tab
        again.  Retiring the backend state then would produce a
        registry/state combination matching neither serial order
        (gpt-5.6-sol review 3, missed wiring 1) — so the drop stands
        down when :meth:`TabRegistry.reopened_since` reports that a
        newer publication bound the tab again.  A page's ``openTab``
        is none: its row names no chat, and the tab it lists starts
        from that row, with nothing of the closed one.  A token-0
        duplicate close (the registry did not list the tab) passes
        the clock OBSERVATION drawn by
        :meth:`TabRegistry.clock` right after :meth:`TabRegistry.close_tab`
        instead, so a reopen republishing the tab after the close
        observed it absent makes this drop stand down exactly like a
        real removal's tail; a tab that was never published (sub-agent
        tabs) has generation 0 — never greater than any token — and is
        dropped unconditionally, as before.  ``None`` (direct callers
        with no registry ordering) keeps the unconditional behaviour.

        Removes the tab from
        the agent-state registry, cleans up per-tab printer
        state (bash buffers, recordings), and drops the persist-agent
        reference.

        When the tab is currently running a task or a merge/discard,
        the state is **not** removed immediately — the running agent
        must be allowed to finish: closing a chat tab does NOT stop a
        running agent task.  Instead the
        tab is marked ``frontend_closed = True`` so that
        :meth:`_dispose_if_closed` will tear it down later, once the
        last lifecycle flag drops to false.

        When the tab has a pending worktree (no active task / merge),
        the worktree is released (just like starting a new task
        would) before removing the tab, so the worktree branch and
        directory are not orphaned.  The state is claimed
        (``is_merging``) for that disposal and unregistered only
        afterwards — see :meth:`_teardown_tab_resources` for why the
        order matters.

        Args:
            tab_id: The frontend tab identifier being dropped.
            removal_token: See above.
            run_token: The run a close named (:meth:`_close_tab`), ``""``
                for none: the state of another run, admitted in the
                tab since that close checked its run, is not dropped.
        """
        # Reached from the task thread too (``_registry_update_tab``
        # displacing an older tab at task startup), so the locked
        # section goes through ``locked_call`` (``kiss.core.locked``).
        teardown, state = locked_call(
            self._state_lock,
            self._drop_tab_state_locked,
            tab_id,
            removal_token,
            run_token,
        )
        if teardown:
            self._teardown_tab_resources(tab_id, state, removal_token=removal_token)

    def _drop_tab_state_locked(
        self,
        tab_id: str,
        removal_token: int | None,
        run_token: str = "",
    ) -> tuple[bool, AgentState | None]:
        """Under ``_state_lock``: the close's linearization point of :meth:`_drop_tab_state`.

        Returns:
            ``(True, state)`` when the caller must run the unlocked
            teardown tail for the claimed *state*; ``(False, None)``
            when the drop stood down, the tab is busy, or it was a
            sub-agent viewer's tab (torn down here).
        """
        state = agent_state.find_by_tab(tab_id)
        if removal_token is not None and self.tab_registry.reopened_since(
            tab_id, removal_token, _run_since_removal(state, removal_token),
        ):
            # A later publication bound the tab again between the
            # registry removal and this cleanup (a row that names a
            # chat, or a newer rowless stamp); it owns the state now
            # (its own rebind runs under this same lock).  A row that
            # names no chat owns nothing: a page opened the tab again,
            # and this cleanup drops what the closed one had.  Not what
            # a run admitted in the tab opened again has, though.
            return False, None
        if run_token and state is not None and state.client_run_token != run_token:
            # Admitted since the close checked its run, not published
            # yet: the tab is this run's, as when it is published.
            return False, None
        if state is not None:
            state.frontend_closed = True
            state.closed_by_run = bool(run_token)
            if state.busy():
                # Retire any rowless capacity-replay stamp HERE, at
                # the close's linearization point: the busy path
                # returns below without reaching
                # ``_teardown_tab_resources``, whose retire would
                # only run at the deferred ``_dispose_if_closed`` —
                # but a pending capacity commit qualified by that
                # stamp would clear ``frontend_closed`` first,
                # reopening the closed backend view and preventing
                # that deferred disposal from ever running
                # (gpt-5.6-sol round-3 review, finding 1).  The
                # retire re-verifies ownership and drops the stamp
                # in ONE registry-locked step
                # (:meth:`TabRegistry.finalize_removal`): a replay
                # stamped BEFORE it stands down at its commit,
                # while one stamped after it (or between the guard
                # above and this line) survives and re-bumps the
                # generation, superseding the close as on the
                # immediate path (gpt-5.6-sol round-6 review,
                # finding 1).  A no-op when the tab has a registry
                # row (the row's own publication token belongs to
                # its owner).
                if removal_token is not None:
                    self.tab_registry.finalize_removal(
                        tab_id,
                        removal_token,
                    )
                else:
                    self.tab_registry.retire_unregistered(tab_id)
                # The task keeps running with no tab showing it.  Drop
                # the tab's printer subscriptions now (the task's
                # recording is per task and survives): the viewer
                # registry then lists only OPEN tabs, which is what
                # ``SorcarAgent._subagent_parent_tab_id`` relies on to
                # parent later spawns under the tab a history reopen
                # gave the chat instead of this closed one.  Under the
                # lock, after the reopen check above: a replay that
                # republished this id either landed before (this close
                # stood down) or commits after, re-subscribing the tab
                # (``_commit_replay_publication``).  The one subscription
                # kept is a local client's (``_headless_client_task``),
                # marked headless so the tab is still no viewer.
                keep = self._headless_client_task(tab_id, state)
                self._printer_cleanup_tab(tab_id, keep, headless=bool(keep))
                return False, None
            state.is_merging = True
            # Published with every claim that retires a
            # worktree so shutdown's ``_await_active_merges``
            # waits for it (see ``_handle_worktree_action``).
            state.merge_thread = threading.current_thread()
            state.merge_server = (state.merge_thread, self._admission)
        elif "__sub_" in tab_id:
            # A sub-agent viewer's tab: nothing to retire outside the
            # lock, and a resume of it publishes nothing the unlocked
            # tail could check (no registry row), so that tail would
            # drop the subscription and pin of a resume that landed
            # before it.  Torn down in this same step, the close is
            # wholly before a resume or wholly after it.
            self._finish_tab_teardown_locked(tab_id, None, removal_token, False)
            return False, None
        return True, state

    def _dispose_if_closed(self, tab_id: str) -> None:
        """Dispose *tab_id*'s state if the frontend already closed it.

        Invoked at every lifecycle transition that can flip the last
        lifecycle flag to false (task end, merge end).  Pops the state
        only when ``frontend_closed`` is set AND no lifecycle flag is
        still raised; otherwise leaves it alone.  Idempotent and safe
        to call when no state exists for *tab_id*.

        The claim carries an ownership token, exactly like the close
        paths: the teardown runs OUTSIDE the locks, so a capacity
        replay can stamp a fresh rowless generation and commit a
        reopen after the claim — an unqualified teardown would then
        unregister the reopened state and delete its fresh stamp and
        chat view (gpt-5.6-sol round-4 review, finding 1).  The claim
        therefore retires any pre-claim rowless replay stamp and draws
        a clock observation in ONE registry-locked step
        (:meth:`TabRegistry.retire_unregistered_and_observe`), stands
        down when the tab was bound again (only a later republication
        can have given it a row that names a chat;
        :meth:`TabRegistry.reopened_since`), and
        hands the observation to the teardown as its removal token: a
        replay stamped before the claim stands down at its own commit
        (the stamp is gone), while one stamped after it makes the
        teardown stand down.

        Args:
            tab_id: The frontend tab identifier.
        """
        if not tab_id:
            return
        # Runs on the task thread at every lifecycle transition, so
        # the claim goes through ``locked_call`` (``kiss.core.locked``).
        claim = locked_call(self._state_lock, self._claim_closed_tab_locked, tab_id)
        if claim is not None:
            state, token = claim
            self._teardown_tab_resources(tab_id, state, removal_token=token)

    def _claim_closed_tab_locked(self, tab_id: str) -> tuple[AgentState, int] | None:
        """Under ``_state_lock``: claim a closed, idle *tab_id* for disposal.

        Returns:
            ``(state, removal_token)`` for :meth:`_teardown_tab_resources`,
            or ``None`` when the tab is open, busy, reopened or gone.
        """
        state = agent_state.find_by_tab(tab_id)
        if state is None or not state.frontend_closed:
            return None
        if state.busy():
            return None
        token = self.tab_registry.retire_unregistered_and_observe(tab_id)
        if self.tab_registry.reopened_since(tab_id, token):
            # A row names a chat only through a publication AFTER the
            # close that set ``frontend_closed`` (the close removed
            # the row): the reopen owns the tab, and its commit
            # clears the flag under this same lock.  A row that names
            # none owns nothing: a page opened the tab again.
            return None
        state.is_merging = True
        state.merge_thread = threading.current_thread()
        state.merge_server = (state.merge_thread, self._admission)
        return state, token

    def _teardown_tab_resources(
        self,
        tab_id: str,
        state: AgentState | None,
        removal_token: int | None = None,
    ) -> None:
        """Release worktree and per-tab printer state.

        *removal_token* (when given) re-verifies before every
        destructive step that no later publication has reopened the
        tab; see :meth:`_drop_tab_state`.  The re-checks close the
        window between that method's initial check and this tail.

        Shared cleanup tail used by both the immediate (:meth:`_close_tab`)
        and the deferred (:meth:`_dispose_if_closed`) disposal paths.
        The caller must have claimed *state* for this disposal by
        setting ``is_merging`` under ``_state_lock`` (so a concurrent
        close or lifecycle transition sees it busy and defers instead
        of retiring the same worktree twice); the claim is released
        and the state unregistered here.

        The worktree is retired BEFORE the state leaves the registry.
        ``JsonPrinter.live_worktree_branches`` — the reclaim exclusion
        set every other task in this process builds — only sees
        registered states, and ``reclaim_orphaned_worktrees`` exempts
        this process's own pid from the owner protection, so an
        unregistered agent's worktree is fair game for the next
        reclaim.  When the retire keeps the worktree but cannot make
        that decision durable (:meth:`SorcarAgent.retire_for_disposal`
        returns False: the ``kiss-preserve`` marker could not be
        written), the state therefore stays registered — closed,
        idle, still naming the branch — until a later disposal attempt
        (another close, a chat rebind displacing the tab, the next
        ``_dispose_if_closed``) writes the marker and drops it.

        Retiring the worktree here can strand work — a rejected
        pre-commit hook leaves the changes in the worktree directory,
        and a conflicting merge leaves them on the branch — and the
        agent records where to find them as a pending warning.  Those
        warnings are flushed before the printer is torn down, because
        after that there is nothing left to say it on and the user
        would never learn their work survived.

        Args:
            tab_id: The frontend tab identifier being disposed.
            state: The claimed agent state, or ``None`` when the tab
                never ran a task (e.g. ``closeTab`` for an unknown
                id).
        """
        wt_agent = state.agent if state is not None else None
        try:
            if wt_agent is not None and getattr(wt_agent, "_wt_pending", False):
                try:
                    wt_agent.retire_for_disposal()
                    wt_agent._flush_warnings(self.printer)
                except Exception:  # pragma: no cover — git/printer failure
                    logger.debug("Worktree release on tab close failed", exc_info=True)
        finally:
            # The claim is released whatever the retire did — a
            # ``BaseException`` escaping it (the stop interrupt the
            # model layer raises for a failed auto-commit message when
            # the thread's stop signal is set) once left ``is_merging``
            # stuck, and every later main-tree run on the repo was
            # refused as "a worktree merge in progress".  The agent
            # keeps ``_wt`` exactly while its claim is retained
            # (``retire_for_disposal`` returns ``_wt is None``), so the
            # keep/unregister decision reads that instead of a result
            # the interrupted retire never returned.
            self._finish_tab_teardown(tab_id, state, removal_token)

    def _finish_tab_teardown(
        self,
        tab_id: str,
        state: AgentState | None,
        removal_token: int | None,
    ) -> None:
        """Release the disposal claim and drop the tab's server-side state.

        The locked tail of :meth:`_teardown_tab_resources`; see there
        for the ownership rules.  The state stays registered when its
        agent still holds a worktree claim (the retire kept the
        worktree but could not make that decision durable, or never
        finished), so a later disposal attempt can retry.

        Args:
            tab_id: The frontend tab identifier being disposed.
            state: The claimed agent state, or ``None`` when the tab
                never ran a task.
            removal_token: The registry observation taken at claim
                time, or ``None`` for callers with no registry ordering.
        """
        wt_agent = state.agent if state is not None else None
        claim_retained = bool(wt_agent is not None and getattr(wt_agent, "_wt_pending", False))
        # On the task thread for a displaced or deferred-disposed tab:
        # ``locked_call``, never ``with`` (see ``kiss.core.locked``).
        locked_call(
            self._state_lock,
            self._finish_tab_teardown_locked,
            tab_id,
            state,
            removal_token,
            claim_retained,
        )

    def _finish_tab_teardown_locked(
        self,
        tab_id: str,
        state: AgentState | None,
        removal_token: int | None,
        claim_retained: bool,
    ) -> None:
        """Under ``_state_lock``: the destructive tail of :meth:`_finish_tab_teardown`."""
        # ONE ``_state_lock`` section for every destructive step, with
        # ONE atomic ownership decision (``finalize_removal``: re-check
        # + rowless stamp retirement under a single registry lock
        # acquisition) at its head.  Splitting the tail into two locked
        # sections, each guarded by its own registry reads, left seams
        # where a rowless capacity replay could stamp between a guard
        # and the destructive step it protected — the stale teardown
        # then unregistered the reopened state or erased the fresh
        # stamp (gpt-5.6-sol round-6 review, finding 1).  Now a stamp
        # lands strictly before the decision (the teardown stands down
        # wholesale; the replay's commit, which also takes
        # ``_state_lock``, wins) or strictly after it (the stamp
        # survives and the commit replays into a fully torn-down tab —
        # the serial "closed, then reopened" order).
        if state is not None:
            state.is_merging = False
            state.merge_thread = None
        if removal_token is not None:
            if not self.tab_registry.finalize_removal(
                tab_id,
                removal_token,
                _run_since_removal(agent_state.find_by_tab(tab_id), removal_token),
            ):
                # Reopened since the claim (e.g. while the worktree
                # was being retired): the new publication owns this
                # state — and any fresh rowless stamp — from here on.
                # So does a run admitted since in the tab a page opened
                # again: the view is that run's by now.
                return
        else:
            # Direct callers with no registry ordering keep the
            # unconditional behaviour; the retire is a no-op when
            # the tab has a registry row (the row's own publication
            # token must survive for its owner).
            self.tab_registry.retire_unregistered(tab_id)
        if state is not None:
            if claim_retained:
                logger.warning(
                    "Tab %s closed but its worktree's keep-for-review "
                    "decision is not durable yet; keeping its state "
                    "registered so the worktree stays protected",
                    tab_id,
                )
            else:
                agent_state.unregister(state.task_id, state)
        self._printer_cleanup_tab(tab_id)
        self._tab_chat_views.pop(tab_id, None)
        self._tab_opened_task_ids.pop(tab_id, None)

    def _pin_opened_task(self, tab_id: str, task_id: str | None) -> None:
        """Record which task *tab_id* was opened on, under ``_state_lock``.

        Args:
            tab_id: The frontend tab id.
            task_id: The task the tab is pinned to; ``""``/``None``
                unpins it (the tab tracks the chat's latest task).
        """
        with self._state_lock:
            if task_id:
                self._tab_opened_task_ids[tab_id] = str(task_id)
            else:
                self._tab_opened_task_ids.pop(tab_id, None)

    def _new_chat(self, tab_id: str) -> None:
        """Start a new chat session for the given tab.

        The frontend's ``createNewTab`` flow issues ``newChat`` for a
        tab id it just minted, right after the ``openTab`` that shows
        the tab on every page.  Another page may start a task in the
        tab from then on, so the tab is put back to a blank chat as the
        command arrives, before the default model is read (a model
        listing can take seconds), and not at all while a task of the
        tab's own runs, decided in the ``_state_lock`` section that
        drops the tab's view, subscriptions and picks (a run is
        admitted under that lock): put back then, or in part after it,
        the tab lost the stream, the chat or the picks of the task
        running in it.

        The tab starts with no folder and no model of its own (picks
        made in it before are dropped, on every page): its tasks run in
        the folder and on the model of their project, else on the
        defaults, of which ``showWelcome`` names the model (re-read
        from ``config.json`` first).  The welcome is of the blank chat:
        it is not sent once a task runs in the tab, or the tab shows
        another chat, by the time the model is read.

        Args:
            tab_id: The frontend tab identifier (a freshly-minted uuid).
        """
        if not tab_id:
            logger.debug("newChat ignored: empty tabId")
            return
        with self._state_lock:
            state = agent_state.find_by_tab(tab_id)
            if state is not None and state.running():
                logger.debug("newChat ignored: a task runs in tab %s", tab_id)
                return
            self._tab_chat_views.pop(tab_id, None)
            self._tab_opened_task_ids.pop(tab_id, None)
            self._printer_cleanup_tab(tab_id)
            unpicked = self.tab_registry.pick(tab_id, work_dir="", model="", save=False)
            shown = self._shown_view_locked(tab_id)
        if unpicked:
            # Written with the lock free: no tab's command waits for the disk.
            self.tab_registry.flush()
            self._publish_tabs_state()
        model = self._refresh_default_model()[1]
        with self._state_lock:
            state = agent_state.find_by_tab(tab_id)
            taken = (
                state is not None and state.running()
                or self._shown_view_locked(tab_id) != shown
            )
        if taken:
            logger.debug("showWelcome dropped: tab %s was taken since its new chat", tab_id)
            return
        self.printer.broadcast({"type": "showWelcome", "tabId": tab_id, "model": model})

    def _defer_replay(
        self,
        chat_id: str,
        tab_id: str,
        task_id: str | None,
        conn_id: str,
    ) -> None:
        """Offer *tab_id*'s transcript to one client instead of sending it.

        A (re)connecting client's ``ready`` replays only the tab it is
        showing; every other chat-bound registry tab goes through here,
        which reads nothing from the events table.  The client learns
        the tab's running state (its header spinner), any pending
        question, and gets a ``replay_deferred`` event it answers with
        a connection-scoped ``resumeSession`` when the user opens the
        tab.  Twenty open tabs used to cost a reconnecting laptop
        twenty full transcripts (hundreds of megabytes over a tunnel)
        and froze the daemon while it loaded and serialized them.

        The running state is always re-sent, whatever flag the client
        kept from before its outage: ``running:true`` for a tab whose
        task is still going (the attached source's optimistic status,
        or the tab's own run through :meth:`_broadcast_replay_status`
        when the attach resolved nothing), ``running:false`` for an
        idle tab, so a background tab's spinner matches the daemon
        even though the client missed the run's start or end.

        A deferral reads the tab's CURRENT view, it does not rebind it
        (audit V5 F4): the ``ready`` fan-out works from a registry
        snapshot, and another surface can close the tab, or resume a
        different chat (or task) into it, before this deferral acts on
        it.  So the view the tab shows (:meth:`_shown_view_locked`) is
        re-checked and the attach performed in ONE ``_state_lock``
        section — a stale snapshot attaches nothing, pins nothing and
        announces nothing — and the tail (status, offer, pending
        state, descendants) is fenced by :meth:`_tab_bound_to` like a
        full replay's.  The validated chat is mirrored into the chat
        view in the same section (as :meth:`ready_tab_sync` does): a
        deferral landing between another replay's registry
        publication and its commit is a read of THAT replay's view,
        and its owner's commit writes the same chat.  A tab closed
        since the snapshot shows nothing: pinned and subscribed here,
        it was a viewer of the chat's run again, on no surface (audit
        2026-11-11).

        Args:
            chat_id: The chat the registry binds *tab_id* to.
            tab_id: The frontend tab id.
            task_id: The task the tab is pinned to (``""``/``None``
                when it tracks the chat's latest task).
            conn_id: The connection the deferral is scoped to.
        """
        if not tab_id:
            return
        pinned = str(task_id or "")
        # The tab's user gets what they may read, as in a full replay
        # (:meth:`_replay_session`): nothing of the chat closes the tab,
        # and a pin on a task that is not theirs to read is taken back.
        viewer = self._tab_viewer(tab_id)
        if not access.tab_access(viewer, chat_id)[0]:
            self._close_tab(tab_id)
            return
        if pinned and not access.task_mode(viewer, pinned):
            self._unpin(tab_id, pinned)
            pinned, task_id = "", None
        with self._state_lock:
            if self._shown_view_locked(tab_id) != (chat_id, pinned):
                return
            self._tab_chat_views[tab_id] = chat_id
            self._pin_opened_task(tab_id, task_id)
            source, _source_task_id, _recording = self._attach_viewer_to_running_chat(
                chat_id,
                tab_id,
                task_id=task_id or None,
            )
            # Decided and sent under the lock, like every viewer status
            # broadcast: a run the user starts on this tab meanwhile
            # publishes its ``running:true`` under the same lock, and a
            # stale ``running:false`` after it would kill its spinner.
            owner_decides = source is None or self._viewer_owns_other_busy_run(
                tab_id, source,
            )
            if owner_decides:
                # Nothing live attached, or the tab's own busy run
                # outranks the pinned source it views (the optimistic
                # status below would be withheld): the owner decides,
                # and only the (re)connecting client needs the answer.
                self._broadcast_replay_status(
                    tab_id, {"connId": conn_id}, chat_id=chat_id, task_id=pinned,
                )
        if not owner_decides:
            assert source is not None
            self._broadcast_viewer_running(
                tab_id,
                source,
                source.run_start_ms,
                chat_id=chat_id,
                task_id=pinned,
            )
            # The source may have ended inside the attach window: its
            # end-of-run fan-out already told EVERY client
            # ``running:false`` BEFORE the optimistic ``running:true``
            # above (which, like the tab, reaches every surface), so
            # the correction must reach every client too — scoped to
            # one connection it stranded the other surfaces' spinners
            # (audit 2026-10-12).  No transcript was replayed, so the
            # terminal result is not re-sent here.
            self._finalize_viewer_attach(
                tab_id, source, [], {}, chat_id=chat_id, task_id=pinned,
            )
        # The task this offer stands for: the tab's pin, or else the
        # chat's latest task, which the offer of an unpinned tab names
        # (``latestTaskId``).  Only that task's sub-agent tabs are
        # announced below, so a client whose tab still shows another
        # task of the chat (one replaced while it was away) asks about
        # the sub-agent tabs it kept (``askUnconfirmedSubagents`` in
        # main.js) instead of showing a finished one running until the
        # user opens the chat.
        offer = {
            "type": "replay_deferred",
            "tabId": tab_id,
            "chatId": chat_id,
            "taskId": pinned,
            "connId": conn_id,
        }
        parent_task_id = pinned
        if not pinned:
            row = _load_latest_chat_events_by_chat_id(
                chat_id, visible=access.visible_tasks_sql(viewer),
            )
            parent_task_id = (_coerce_id(row.get("task_id")) or "") if row else ""
            offer["latestTaskId"] = parent_task_id
        with self._state_lock:
            if not self._tab_bound_to(tab_id, chat_id, pinned):
                return
            self.printer.broadcast(offer)
        self._emit_pending_ask(tab_id)
        self._emit_pending_worktree(tab_id)
        # The tab's running sub-agents are announced too (their tabs
        # must be open on this surface), their transcripts deferred the
        # same way.
        if parent_task_id:
            self._open_persisted_subagent_tabs(
                parent_task_id=parent_task_id,
                parent_tab_id=tab_id,
                conn_id=conn_id,
                root=(tab_id, chat_id, pinned),
            )

    def _unpin_past_of_running_chat(
        self, tab_id: str, chat_id: str, row: dict[str, Any],
    ) -> bool:
        """Tell whether *row*, the task a replay names, is past in a running chat.

        A tab shown a finished task of a chat is attached to the chat's
        run when there is one (:meth:`_attach_viewer_to_running_chat`):
        it is told it is running and receives that run's output.  With
        the finished task's transcript on screen the page takes the
        output into it and shows the task as running until its end
        time passes.  Such a replay shows the chat's run instead, and
        a tab pinned to that task (a pin saved while the chat was
        idle, which every ``ready`` would replay) is unpinned on every
        surface, in the lock section that judges it: a pin on another
        task, published by a click meanwhile, stays.  A sub-agent's
        row is its own view and stays.

        Args:
            tab_id: The tab the replay is for.
            chat_id: The chat *row* belongs to.
            row: The task the replay names.

        Returns:
            True when the replay must go on without the task.
        """
        task_id = str(row.get("task_id") or "")
        with self._state_lock:
            if not self._past_of_running_chat_locked(chat_id, row):
                return False
            if self._tab_opened_task_ids.get(tab_id) == task_id:
                del self._tab_opened_task_ids[tab_id]
            unpinned = self.tab_registry.unpin_task(tab_id, task_id, save=False)
        if unpinned:
            self.tab_registry.flush()  # with the lock free (:meth:`TabRegistry.pick`)
            self._publish_tabs_state()
        return True

    def _past_of_running_chat_locked(self, chat_id: str, row: dict[str, Any]) -> bool:
        """Under ``_state_lock``: whether *row* is a task that is over in the running *chat_id*.

        The judgment of :meth:`_unpin_past_of_running_chat`, which
        ``_replay_session`` repeats in the lock section that attaches
        the tab: a run of the chat admitted after the first one is
        the run that attach subscribes the tab to.
        """
        if isinstance(_extra_dict(row.get("extra")).get("subagent"), dict):
            return False
        named = agent_state.agent_states.get(str(row.get("task_id") or ""))
        if named is not None and named.running():
            return False
        return chat_id in self._get_running_chat_ids()

    def _replay_session(
        self,
        chat_id: str,
        tab_id: str = "",
        task_id: str | None = None,
        conn_id: str = "",
        replay_id: str = "",
        recovery: bool = False,
        lazy: bool = False,
        marker: dict[str, Any] | None = None,
        compact: bool = False,
        refresh: bool = False,
    ) -> None:
        """Replay recorded chat events for a previous chat session.

        Sets the tab's agent chat_id to match the resumed session.
        The tab_id (frontend routing key) does not change.

        When ``tab_id`` is empty the call is a no-op — the previous
        behavior of synthesizing a phantom tab keyed by ``chat_id``
        violated per-tab state isolation (C2/C3 fix).

        Loading a chat never touches the tab's ``use_parallel``, which
        mirrors a toolbar toggle (global UI state the user owns).  The
        folder and the model picked in the tab were picked for the chat
        it showed: the registry drops them when the tab comes to show
        another one (:meth:`TabRegistry.update_tab`).

        Args:
            chat_id: The string chat session identifier to replay.
            tab_id: The frontend tab identifier.
            task_id: Optional task row ID.  When provided, load this
                specific task instead of the latest task in the chat
                session.  This is used when the user clicks a specific
                task in the history panel.  A finished task of a chat
                that is running is not shown this way: the tab is
                attached to the chat's run all the same, so it gets
                that run's transcript (:meth:`_unpin_past_of_running_chat`).
            conn_id: When non-empty, the ``task_events`` transcripts are
                delivered ONLY to this connection.  A (re)connecting
                client's ``ready`` resumes every bound registry tab to
                rebuild its own view; broadcasting those replays would
                make every other window rebuild transcripts it already
                shows.  ``""`` (a user's history click) reaches every
                client, since the other windows mirror the same tab and
                have no other way to learn its new transcript.  The tab
                binding (``tabs_state``) and a live task's
                ``running:true`` are always broadcast; the status
                that precedes a transcript with nothing live attached
                (:meth:`_broadcast_replay_status`) is scoped like the
                transcript.  A scoped replay of a chat tab refreshes
                the view the tab has (:meth:`_shown_view_locked`) and
                publishes nothing: a tab closed since the client's
                snapshot is left alone (not reopened, not subscribed,
                sent nothing), one rebound since gets the chat it
                shows now.
            replay_id: When non-empty, echoed as ``replayId`` on every
                frame of the answer (the transcript, the status or
                ``subagentDone`` standing in for it, the sub-agent
                announcements and offers that follow), so a
                daemon that forwarded the resume for one of its
                clients (:mod:`kiss.server.remote_tabs`) can tell the
                answer from the tab's other frames.
            recovery: A ``daemon_client`` run re-attaching after a
                dropped connection (``_Inbox.reconnect``), not a user
                asking for the tab: the connection gets its
                subscription, status and transcript back, and nothing
                else changes — the tab is not (re)published, its
                ``frontend_closed`` and chat-view binding stay as they
                are, a sub-agent tab is not announced.  A tab the user
                closed while the run went on thus stays closed on every
                surface, its subscription headless exactly as the close
                left it (:meth:`_attach_viewer_to_running_chat`,
                :meth:`_drop_tab_state_locked`); audit1101 S4 F2.
                The client names the last row it saw of its run (its
                run token while it saw none), and each ``<task>`` block
                of the run has a row of its own, found in the history
                by its id (:func:`kiss.server.task_runner._run_row_id`):
                the answer is what each row spent and returned, oldest
                block first (:meth:`_replay_row_spend`; while the run
                is on, a row only once it is finished), then, while
                the run is on, what it has recorded (and the row of
                that block again once it is over), so a block that
                ran while the client was away is in its totals, and the
                last block's result is the one it returns.  Nothing of
                it rests on what the daemon remembers of the run: the
                tab may be closed and disposed of, the daemon restarted.
            lazy: The page loads the transcript in pieces
                (:mod:`kiss.server.lazy_replay`): the ``task_events``
                carry the outline of a running task, or the results of
                a finished one beside a ``trajectory`` stub, and the
                page asks for the rest as its panels are opened
                (:meth:`task_events_piece`).
            compact: With *lazy*, the page shows a running task in
                compact mode: the outline leaves out the panels compact
                mode's Trajectory line stands for, and the page asks
                for a full replay when the reader opens that line
                (:func:`_replay_events`).
            marker: The ``replayDone`` the asker is sent once the replay
                is over (``None``: none), told here as ``attached``
                whether the tab was attached to a running task.  A
                recovering client takes what its tab is sent meanwhile
                for its run's only then: once its run is over, the
                tab's events are those of a run started in it since.
            refresh: The tab shows this chat view already: the replay
                refreshes it as a connection-scoped one does, sent to
                the connections *conn_id* names (every one for
                ``""``), and publishes nothing.  A replay done again
                because a run of the chat was admitted after its
                attach (:meth:`_admitted_since_locked`) is one: its
                first pass published the view, and published again it
                reopened a tab closed since.
        """
        if not tab_id:
            logger.debug("_replay_session called without tab_id; ignoring")
            return
        replay_scope: dict[str, Any] = {"connId": conn_id} if conn_id else {}
        if replay_id:
            replay_scope["replayId"] = replay_id
        # A chat is shown task by task: the tab gets what its user may
        # read, whoever asked for the replay.
        viewer = self._tab_viewer(tab_id)
        row = None
        live: AgentState | None = None
        # A recovering client's run: what the client names it by (a row
        # of it, or its token) and its rows so far, oldest block first.
        run_name = task_id if recovery and task_id else ""
        run_rows: list[str] = []
        if task_id is not None:
            row = _load_chat_events_by_task_id(task_id, with_events=False)
            if row and not access.task_mode(viewer, task_id):
                # Not the tab's user's to read (a share was taken back
                # since the tab was pinned to it): a recovery is
                # answered with nothing, and the tab shows what its
                # user may read of the chat it is bound to.
                if recovery:
                    return
                self._unpin(tab_id, task_id)
                task_id = row = None
            if row:
                chat_id = str(row.get("chat_id", "") or chat_id)
                if not recovery and self._unpin_past_of_running_chat(tab_id, chat_id, row):
                    task_id = None
                    row = None
            elif task_id is not None:
                # A run in its setup window has no row yet: a client
                # that lost its connection then names it by the token
                # it stamped on the ``run`` or by the provisional key.
                # The chat's latest row would be ANOTHER task's
                # transcript, whose result the client would take for
                # its run's (audit1101 S4 F1).  The state is carried,
                # not its key: the worker re-keys it to the row id when
                # it allocates the row, possibly before the attach.
                live = self._live_task_named(task_id)
            if run_name:
                # Read before the attach below, and again after the
                # replay (see the end of this method).
                run_rows = self._readable_rows_of_run(viewer, chat_id, run_name)
        # The row the replay names, judged above to be the one to show.
        named_row = row if row and not recovery else None
        if not row and live is None and not run_name:
            # A recovery is answered from the run it names or from
            # nothing: the chat's latest row is another task's once the
            # daemon lost the run (a restart), and its result would
            # pass for the run's.
            row = _load_latest_chat_events_by_chat_id(
                chat_id, visible=access.visible_tasks_sql(viewer),
            )
        tab_access = access.tab_access(viewer, chat_id)
        marks = _access_marks(tab_access)
        if not tab_access[0]:
            if row is None and not recovery:
                # Nothing of the chat is the tab's user's to read (a
                # share was taken back): the tab closes on every
                # surface, after the status that settles a page that
                # waits for this replay.
                self._broadcast_replay_status(tab_id, replay_scope)
                self._close_tab(tab_id)
                return
            # A task of theirs to read in a chat that gives them no
            # mode (a sub-agent's row in a chat of its own, a
            # recovering run of their own): the frame says what the
            # status frames of the tab say, the access of its user to
            # the chat the tab hangs under, and "to read" without one.
            marks = self.tab_marks(tab_id)
            if not marks.get("access"):
                marks = _access_marks((access.READ, ""))
        no_row = not row
        # A run allocates its history row after setup, so the chat can
        # be live without a row: replay it as an empty row whose
        # transcript is the live recording snapshot below.
        result: dict[str, Any] = row or {
            "task": "",
            "task_id": task_id,
            "chat_id": chat_id,
            "extra": "",
            "events": [],
        }
        extra_raw = _extra_dict(result.get("extra"))
        sub = extra_raw.get("subagent")
        subagent_info: dict[str, object] | None = sub if isinstance(sub, dict) else None

        rebound_task_id = _coerce_id(result.get("task_id"))
        publish_tab = subagent_info is None and bool(chat_id) and not recovery
        # A connection-scoped replay of a chat tab (a ``ready``'s, or
        # the fetch answering a ``replay_deferred`` offer) refreshes
        # the view the tab has: it binds nothing (A18-3).  The client
        # resumed from a snapshot of the registry, and another surface
        # can close the tab or resume another chat into it before the
        # replay acts: published, the stale replay reopened the closed
        # tab on every surface, or rebound the tab to its old chat
        # while only the asking client got that chat's transcript.
        # A resume forwarded by another daemon for one of its clients
        # (``replay_id``) is that daemon's navigation, answered as a
        # history click is.  Decided under the lock, after the live
        # sub-agent check: a sub-agent's tab shows no chat view, so its
        # scoped resume is no refresh either (it replays the run it
        # names, unpublished, fenced by its pin alone).
        requested = (chat_id, str(task_id or ""))
        rebound_state: AgentState | None = None
        attached_task_id = ""
        recording: list[dict[str, Any]] | None = None
        # The view is checked, mirrored, pinned and attached in ONE lock
        # section (as ``_defer_replay`` does): a rebind landing between
        # the check and the attach would leave the tab subscribed to
        # the stale chat's run, with no commit to drop it.  A publishing
        # replay subscribes nothing here: its commit does.
        with self._state_lock:
            if no_row:
                # A sub-agent view tab is not a viewer of the (parent)
                # chat, matching the ``subagent_info`` guard a row
                # provides.
                state = agent_state.find_by_tab(tab_id)
                publish_tab = publish_tab and not (state is not None and state.is_subagent)
            refresh = publish_tab and (refresh or (bool(conn_id) and not replay_id))
            admissions = agent_state.chat_admissions.get(chat_id, 0)
            publish_tab = publish_tab and not refresh
            shown = self._shown_view_locked(tab_id) if refresh else requested
            if refresh and not shown[0]:
                # No surface shows the tab (closed since the client's
                # snapshot): there is no view to refresh, and nothing
                # to send.  Pinned and subscribed here, the closed tab
                # was a viewer of the chat's run again, on no surface
                # (audit 2026-11-11).
                return
            fenced_chat = chat_id if publish_tab or refresh else ""
            # A run of the chat admitted since the named task was
            # judged makes it a past task: attached now, the tab got
            # the run's output under the finished task's transcript.
            stale = shown != requested or (
                named_row is not None and self._past_of_running_chat_locked(chat_id, named_row)
            )
            if not stale:
                if refresh:
                    self._tab_chat_views[tab_id] = chat_id
                elif subagent_info is not None and not recovery:
                    # The sub-agent view is installed here, with its
                    # pin: no chat view (a chat view on the tab is a
                    # chat takeover of it, to the announcement below
                    # as to ``_open_persisted_subagent_tabs``).  The
                    # announcement, the status and the transcript are
                    # delivered only while the tab still shows this
                    # view (``_subagent_view_kept_locked``,
                    # ``_tab_bound_to``; audit V4 F1).
                    self._tab_chat_views.pop(tab_id, None)
                if not publish_tab and not recovery:
                    # A publishing replay's pin is committed with its
                    # chat view (``_commit_replay_publication``): until
                    # then the tab shows the chat it had, and a run
                    # admitted in that chat takes the tab's pin for the
                    # task it continues (``_take_opened_task_pin_locked``).
                    # A recovery describes no view: the pin stays that
                    # of the task the tab shows, another run's once one
                    # was started in the tab after the client's ended.
                    self._pin_opened_task(tab_id, task_id)
                if run_name:
                    # The client's own run, whatever row of it the
                    # client names: attached to while it runs, under
                    # the key it has now (the named row can be a
                    # finished block's), and to no other.
                    live = self._live_task_named(run_name)
                rebound_state, attached_task_id, recording = self._attach_viewer_to_running_chat(
                    chat_id,
                    tab_id,
                    task_id=rebound_task_id,
                    is_subagent=subagent_info is not None
                    or (live is not None and live.is_subagent),
                    replace_subscriptions=True,
                    live=live,
                    recovery=recovery,
                    publishing=publish_tab,
                )
        if marker is not None:
            marker["attached"] = rebound_state is not None
        if stale:
            # Rebound since the client's snapshot: the view the tab has
            # now is what the other surfaces show, so that is what the
            # client gets.  A named task that became a past one is the
            # same view, judged again.
            self._replay_session(
                shown[0], tab_id, task_id=shown[1] or None, conn_id=conn_id,
                replay_id=replay_id, lazy=lazy, marker=marker, compact=compact,
                refresh=refresh,
            )
            return
        _race_delay()  # test hook: widens the attach-to-commit window
        if run_name:
            # A recovering run is answered from the history, row by row
            # (below), and while it is on from what it has recorded:
            # replayed as a chat without rows is, under the key the run
            # has now.  Nothing of it is the transcript read above,
            # which a late charge or the end of a block since that
            # reading would be missing from.
            no_row = True
            result = {
                "task": "", "task_id": None, "chat_id": chat_id, "extra": "", "events": [],
            }
            extra_raw = {}
        elif (
            not no_row
            and task_id is None
            and rebound_state is not None
            and attached_task_id != rebound_task_id
        ):
            # The chat's latest row, read before the attach, is a
            # finished task.  The run the tab was attached to got its
            # row since, or has none yet (its setup, the gap between
            # two subtasks) and is replayed as in a chat without rows.
            row = _load_chat_events_by_task_id(attached_task_id, with_events=False)
            no_row = not row
            result = row or {
                "task": "", "task_id": None, "chat_id": chat_id, "extra": "", "events": [],
            }
            extra_raw = _extra_dict(result.get("extra"))
            rebound_task_id = _coerce_id(result.get("task_id"))
        if no_row:
            # Without a row the live recording is the only copy of what
            # the run has broadcast (the events table is written
            # asynchronously), and a pre-row run's recording (e.g. its
            # setup-failure result) is keyed by the provisional id the
            # state carries — not by the caller's *task_id*, which is
            # None for a plain chat resume (audit0903 F4).  The task
            # panel heading comes from the prompt ``_cmd_run`` stamped
            # on the state, so it is not blanked for the whole setup
            # window.
            rebound_task_id = attached_task_id or None
            if rebound_state is not None:
                result["task"] = rebound_state.last_user_prompt
                if live is not None:
                    # The key the named run's tab was subscribed under:
                    # the row id once the worker allocated the row, the
                    # provisional key before.
                    result["task_id"] = attached_task_id
        if publish_tab:
            # A resumed chat binds + titles the tab for EVERY client:
            # the shared registry is what makes a history click on one
            # client rename the same tab everywhere.  The selected
            # task is persisted too, so the ready replay path keeps a
            # tab pinned to an older task instead of silently
            # switching every client to the chat's latest task.
            # Published BEFORE the ``frontend_closed`` clear below: a
            # stale duplicate close's cleanup tail orders itself on
            # the registry clock, so it either sees this publication
            # and stands down or runs entirely before the commit,
            # which then lands last — the reopened tab can no longer
            # end up published yet marked closed.  The commit is
            # qualified by THIS publication's generation (see
            # ``_commit_replay_publication``): a close that removed
            # the publication, or a newer publication, owns the tab,
            # which this replay has not touched: a replay that fails
            # here leaves nothing behind either.
            # Published before the status and transcript broadcasts
            # below, so a mirroring client never receives events for
            # a tab it has not yet seen in ``tabs_state``.
            self._publish_replay_reopen(
                tab_id,
                chat_id,
                task_id,
                rebound_state,
                admissions,
                title=None if no_row else str(result.get("task", "") or ""),
            )
        elif subagent_info is None and not recovery and not refresh:
            with self._state_lock:
                state = agent_state.find_by_tab(tab_id)
                if state is not None:
                    state.frontend_closed = False
                self._tab_chat_views.pop(tab_id, None)
        # The rest of the replay (status, transcript, attach
        # finalization) is delivered only while the tab still shows
        # this replay's view — its chat (none for a sub-agent view)
        # and selected task (``_tab_bound_to``): a later publication
        # of the tab by another replay owns it, and its frames must be
        # the last the tab receives.  A sub-agent view's frames are
        # fenced the same way (A18-1): a chat takeover of the tab
        # installs a chat view, which the empty chat here never
        # matches.  A recovery describes no view and is not fenced.
        bound_chat = fenced_chat
        bound_task = "" if recovery else str(task_id or "")
        if no_row and rebound_state is None and not run_name:
            # Nothing to replay and nothing attached: settle the flag,
            # or the client keeps waiting for a replay that never comes
            # (the page holds a registry chat open until its state is
            # known, see ``statusKnown`` in main.js).  The tab's owner
            # decides under the lock, so a run the tab owns (one started
            # since the attach, or one of another chat) keeps its spinner.
            # A run another tab started in the chat since the attach,
            # still on or over, is not the owner's to speak for: the
            # tab follows it or shows its row, and is replayed that
            # (:meth:`_admitted_since_locked`).
            # A chat view whose latest task was looked up above (no run
            # was named in its place) has no transcript, and is told so.
            with self._state_lock:
                run = self._chat_run_for_tab_locked(bound_chat, tab_id) if bound_chat else None
                again = (
                    bool(bound_chat)
                    and self._tab_bound_to(tab_id, bound_chat, bound_task)
                    and self._admitted_since_locked(bound_chat, None, admissions)
                    and (run is None or run.tab_id != tab_id)
                )
                if not again:
                    self._broadcast_replay_status(
                        tab_id, replay_scope, chat_id=bound_chat, task_id=bound_task,
                        no_transcript=bool(bound_chat) and live is None,
                    )
            if again:
                self._replay_session(
                    chat_id, tab_id, task_id, conn_id, replay_id, recovery, lazy, marker, compact,
                    refresh=True,
                )
                return
            self._emit_pending_ask(tab_id)
            return

        # A recovery changes no publication state (``recovery`` above)
        # and announces nothing.
        if (
            subagent_info is not None
            and not recovery
            and not self._announce_or_end_subagent_tab(
                tab_id, subagent_info, result, rebound_state, replay_scope, bound_task,
            )
        ):
            # The sub-agent is over and its tab was told to close, or
            # another replay owns the tab since the attach: nothing
            # more to deliver.
            return

        if rebound_state is not None:
            # The live run's stamp (``AgentState.run_start_ms``) is
            # what the originating client's ``status running:true``
            # carried, so a viewer attaching mid-run counts from the
            # same instant; the row's ``startTs`` covers a live state
            # without a stamp (a sub-agent).
            start_ts_for_resume = rebound_state.run_start_ms or _start_ts_from_extra(extra_raw)
            self._broadcast_viewer_running(
                tab_id,
                rebound_state,
                start_ts_for_resume,
                chat_id=bound_chat,
                task_id=bound_task,
            )
        elif subagent_info is None:
            self._broadcast_replay_status(
                tab_id, replay_scope, chat_id=bound_chat, task_id=bound_task, recovery=recovery,
                admissions=admissions,
            )
        # A recovering run's rows, oldest block first: the newest is the
        # last one the client folds, and the run's result and identity
        # are that row's, or those of the block it is in (below).  While
        # the tab is attached to the run, a row is sent here only once
        # it is finished.  Until then the run can record under it, and
        # the tab is sent what it records: the block the tab was
        # attached to, whose recording is replayed below, or the next
        # one, whose row is committed before the run takes its key.
        # The frame of such a row, sent behind an event of its block
        # the tab had just been sent, put the client back on older
        # totals.
        # Every ``task_events`` frame says what the tab's user may do in
        # the chat: the page takes a frame without it for a chat of
        # their own.
        row_scope = {**replay_scope, **marks}
        for row_id in run_rows:
            locked_call(
                TASK_USAGE_LOCK, self._replay_row_spend, row_id, tab_id, row_scope,
                finished=rebound_state is not None,
            )
        replay_payload: dict[str, Any] = {
            "type": "task_events",
            "task": result["task"],
            "task_id": result.get("task_id"),
            "chat_id": chat_id,
            "extra": _extra_for_replay(result.get("extra", "")),
            "tabId": tab_id,
            **marks,
            **self._prompts_taken_from(tab_id),
            **replay_scope,
        }
        # While the task runs the events table lags behind it: display
        # events reach the database through an asynchronous writer, and
        # a tab resumed moments after the task started (the round trip
        # a freshly spawned ``run_parallel`` sub-agent's ``new_tab``
        # triggers) would replay an EMPTY transcript.  The printer's
        # live in-memory recording is the authoritative copy while the
        # task runs.  Snapshotted after the reattach above subscribed
        # the tab, so each live event is either in this snapshot or
        # fanned out after the replay (see ``replay_snapshot``).  The
        # attach's recording is used only when it belongs to the row
        # being replayed (a chat-id fallback can attach another task).
        # Checked against the id captured with the recording, not the
        # state's current ``task_id``: a sequential run re-keys the same
        # state to its next subtask, possibly before this check.
        if attached_task_id != rebound_task_id:
            recording = None
        with ExitStack() as snapshot:
            live_events, stored_events, row_at_cut = locked_call(
                TASK_USAGE_LOCK, self._enter_replay_cut, snapshot, result, rebound_state,
                rebound_task_id, recording, conn_id, tab_id, lazy, no_row,
            )
            # Checked after the send reservation above: a publication
            # that lands later reserves its own transcript's place
            # behind this one, so its transcript is what the tab ends
            # up showing either way.
            if (bound_chat or bound_task) and not locked_call(
                self._state_lock, self._tab_bound_to, tab_id, bound_chat, bound_task,
            ):
                return
            if bound_chat and locked_call(
                self._state_lock, self._past_its_attach_locked, bound_chat, rebound_state,
                admissions, "" if no_row and recording is None else attached_task_id,
            ):
                # A run of the chat was admitted since the attach, or
                # the run attached to started its next task, and its
                # frames are ahead of this reservation (its row too
                # once it is over): the transcript read for the task
                # before it would replace them.  The tab is replayed
                # the chat as it is now, as by a replay asked for now,
                # without a second publication.  (A run admitted, or a
                # task started, from here on sends its frames behind
                # the reservation, where they replace this transcript
                # or run on under it.)
                snapshot.close()
                self._replay_session(
                    chat_id, tab_id, task_id, conn_id, replay_id, recovery, lazy, marker, compact,
                    refresh=True,
                )
                return
            # Read behind the send reservation above, so that the frame
            # lists what waits where it is sent.  (Read before it, the
            # list put back a message that was answered meanwhile, which
            # the tab had been told.)
            waiting = self._waiting_marks(viewer, chat_id)
            if live_events:
                # The run may have ended, and been charged, since the attach.
                replayed_events = _ending_with_row_totals(
                    _replay_events(
                        result, live_events, str(result.get("task_id") or ""), lazy, live=True,
                        compact=compact,
                    ),
                    row_at_cut,
                )
            elif stored_events is not None:
                replayed_events = stored_events
            else:
                # Nothing is attached, so nothing of the task follows
                # this frame: its stored transcript is read behind the
                # reservation above, outside the lock, and holds what
                # every charge over by then wrote.  (Read with the row,
                # before the attach, it lacked what the row got since,
                # and its frame replaced what the tab had been sent of
                # that.)
                replayed_events = _stored_replay_events(result, lazy, live=False, no_row=no_row)
            if replayed_events or not run_name:
                # A recovering client takes a transcript for a task of
                # its run: an empty one (the run is over, or has
                # recorded nothing under its key) would cost it the
                # result its rows' frames above hold.
                self.printer.broadcast(
                    {**replay_payload, **waiting, "events": replayed_events},
                )
        if rebound_state is not None:
            self._finalize_viewer_attach(
                tab_id,
                rebound_state,
                replayed_events,
                replay_payload,
                result,
                chat_id=bound_chat,
                task_id=bound_task,
                lazy=lazy,
            )
        if attached_task_id in run_rows:
            # What the block the tab was attached to had recorded is
            # behind its row once the block is over (a late charge is
            # in the row alone), and was sent after the row's frame.
            locked_call(
                TASK_USAGE_LOCK, self._replay_row_spend, attached_task_id, tab_id, row_scope,
                finished=True,
            )
        if run_name and (
            run_rows != self._readable_rows_of_run(viewer, chat_id, run_name)
            or (rebound_state is not None and rebound_state.task_id != attached_task_id)
        ):
            # A block of the run got its row, or the run the key of its
            # next block (whose row was committed before the attach),
            # while the rows above were replayed.  Its events may have
            # reached the client ahead of those frames, whose older
            # result would then pass for the run's: replayed once more,
            # with that row, attached under that key.  (A row is
            # committed before the run takes its key, and the key
            # before the block's first event: the same rows and the
            # same key at both readings means every event of a later
            # block follows the frames above.  A run whose row was
            # deleted meanwhile is replayed once more too, without it.)
            self._replay_session(
                chat_id, tab_id, task_id, conn_id, replay_id, recovery, lazy, marker, compact,
            )
            return
        self._emit_pending_ask(tab_id)
        if subagent_info is not None and not recovery:
            # Announced running above.  A child that finished meanwhile
            # broadcast its ``subagentDone`` before the announcement
            # reached a client still opening the tab, which would show
            # the finished sub-agent as a tab nothing closes: tell it
            # again, as ``_open_persisted_subagent_tabs`` does for the
            # children it announces.
            sub_task_id = str(result.get("task_id") or "")
            with self._state_lock:
                if _subagent_is_done(sub_task_id):
                    self._end_subagent_view_locked(tab_id, sub_task_id, replay_scope)
        self._emit_pending_worktree(tab_id)

        # A resumed sub-agent may itself have fanned out: its running
        # descendants' tabs must reach this client too.  Every replay,
        # a history click's included, announces the running children
        # and defers their transcripts until a client opens their tabs.
        if rebound_task_id:
            self._open_persisted_subagent_tabs(
                parent_task_id=rebound_task_id,
                parent_tab_id=tab_id,
                conn_id=conn_id,
                replay_id=replay_id,
                # Fenced like the transcript above.
                root=(tab_id, bound_chat, bound_task) if bound_chat or bound_task else None,
            )

    @staticmethod
    def _readable_rows_of_run(viewer: access.Viewer, chat_id: str, run_name: str) -> list[str]:
        """Return the rows of the run a recovering client names that *viewer* may read.

        Args:
            viewer: The user of the client's tab.
            chat_id: The chat the run is in.
            run_name: A row of the run, or its token.

        Returns:
            The ids of the run's rows so far, oldest block first; none
            of a run that is not the viewer's to read.
        """
        return [
            row_id for row_id in _rows_of_run(_chat_task_tree(chat_id), run_name)
            if access.task_mode(viewer, row_id)
        ]

    def _replay_row_spend(
        self, task_id: str, tab_id: str, replay_scope: dict[str, Any], finished: bool = False,
    ) -> None:
        """Send a recovering client what row *task_id* of its run spent and returned.

        One ``task_events`` frame of the recovery's replay
        (:meth:`_replay_session`), read and sent with
        ``TASK_USAGE_LOCK`` held.  It holds the row's settings, usage
        and result events and no other: that is all a ``daemon_client``
        run takes from a transcript, and a reconnect then costs a few
        events for each ``<task>`` block, not the block's transcript.
        The client folds a replayed row from nothing
        (``daemon_client._Inbox.absorb_replay``), and the row's late
        charges are in its transcript
        (:func:`kiss.server.task_update.charge_side_channel_usage`),
        so the row counts once and whole however much of it the client
        saw live.  A late charge sends the row's new totals and writes
        them to the transcript under the same lock: it is in this
        frame, or its own event follows the frame.  (Read and sent
        apart, a charge between the two reached the client first, and
        the frame's older totals then replaced it.)  ``run_continues``
        marks the frame of a block the run is not known to have ended
        with (:func:`kiss.server.task_runner._run_goes_on`): what that
        block returned is not the run's result.

        Args:
            task_id: A row of the run.
            tab_id: The run's tab.
            replay_scope: The ``connId`` / ``replayId`` stamps of the
                replay's frames.
            finished: Send the frame only when the row's final save is
                committed: until then what its block has recorded is
                ahead of the row (the events table is written
                asynchronously).
        """
        if finished and not task_end_ms(task_id):
            return
        row: dict[str, Any] | None = _load_chat_events_by_task_id(task_id)
        if row is None:
            return
        spend = [ev for ev in row["events"] if ev.get("type") in _RECOVERY_EVENT_TYPES]
        self.printer.broadcast(
            {
                "type": "task_events",
                "task": row["task"],
                "task_id": task_id,
                "chat_id": row["chat_id"],
                "extra": _extra_for_replay(row["extra"]),
                "events": _replay_events(row, spend, ""),
                "run_continues": _run_goes_on(row["events"]),
                "tabId": tab_id,
                **replay_scope,
            }
        )

    def _enter_replay_cut(
        self,
        snapshot: ExitStack,
        session: dict[str, Any],
        source: AgentState | None,
        task_key: str | None,
        recording: list[dict[str, Any]] | None,
        conn_id: str,
        tab_id: str,
        lazy: bool,
        no_row: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
        """Under ``TASK_USAGE_LOCK``: take a replay's place in the send queues, and what it shows.

        A tab shows the totals of the usage event it was sent last, or
        of the last one in the transcript that replaced what it showed.
        They never go back as long as a transcript shows its task as it
        was where the transcript's place in the send queues was taken:
        every usage event sent before that place is in it, and none
        sent behind it is.  Two kinds of events carry totals:

        * A run's own are recorded and sent in one hold of the
          printer's ``delivery_lock``, the hold
          :meth:`JsonPrinter.replay_snapshot` copies the recording and
          takes the place in.
        * A late charge of a finished row updates the row, sends its
          new totals to the tabs subscribed to it and writes them to
          its stored transcript in one hold of ``TASK_USAGE_LOCK``
          (:func:`kiss.server.task_update.charge_side_channel_usage`),
          which a run's final save holds too.  The place is therefore
          taken with that lock held, and what the replay shows of the
          row is read in the same hold.

        A tab attached to *source* is subscribed to the task, so usage
        events follow its transcript.  Read in this hold are the row,
        whose totals end a replay of the recording once the run is
        over (:func:`_ending_with_row_totals`), and, when the run has
        recorded nothing to show (it has just started, or has freed
        the recording), the stored transcript, before the place is
        taken.  (Both were read behind the place.  The row then held a
        charge whose own totals a waiting older one replaced, and so
        did the stored transcript, which held as well what the run had
        recorded behind the place and the tab was sent again.)

        What the run records between that reading and the place is in
        the recording, which is then replayed instead, unless the run
        has freed it by then: a sub-agent's run frees its own at its
        end.  The transcript read is therefore sent only if the task
        has stored nothing since (``persistence._task_events_stamp``,
        taken before the reading and behind the place: an event is
        queued for the transcript in the hold of ``delivery_lock`` it
        is sent in), and is read again, for a new place, if it has.
        (Sent as read, it put the tab back on what the task showed
        before the run's last events.)

        The row, the transcript and the recording are those of one
        key: the one the tab was subscribed under, or, for a run that
        had no row and no recording at the attach, the key the run has
        at the place, its row's once it has one
        (:meth:`_enter_run_snapshot`).  (Read under the key the replay
        names, a run that got its row since, ended and was charged had
        none: its transcript put the tab back on the totals the run
        ended with.)

        Without *source* the replay dropped the tab's subscriptions
        (:meth:`_attach_viewer_to_running_chat`) and nothing of the
        task follows its transcript: only the place is taken here, so
        that a charge that has sent its totals has written them too,
        and the caller reads the stored transcript behind the place,
        outside the lock every task's charges and final saves wait for.

        Args:
            snapshot: The stack the snapshot is entered on; the caller
                builds and sends the replay inside it, outside the lock.
            session: The row the replay names, read without its events,
                or what stands for a run without a row.
            source: The run the tab was attached to, or ``None``.
            task_key: The key the tab was subscribed under.
            recording: The recording the attach captured, if it is the
                replayed row's, else ``None``.
            conn_id: The connection a scoped replay is sent to, or ``""``.
            tab_id: The tab the replay is stamped with.
            lazy: The replay sends the transcript's first piece.
            no_row: *session* stands for a run without a row.

        Returns:
            ``(recorded, stored, row)``: the display events of the
            recording, the events of the stored transcript to send when
            there are none (``None``: not read), and the row of the
            task they are of.
        """
        if source is None:
            reserved = self.printer.replay_snapshot("", conn_id, tab_id=tab_id)
            return snapshot.enter_context(reserved), None, {}
        rowless = no_row and recording is None
        while True:
            key = source.task_id if rowless else task_key or ""
            row = _task_row(key)
            # The transcript stored of the run: its row's, the session's if that is a row.
            shown, stored_id = (row, key) if rowless and row else (session, "" if no_row else key)
            stored = stamp = None
            if recording is None or not any(
                ev.get("type") in _DISPLAY_EVENT_TYPES for ev in recording
            ):
                stamp = _task_events_stamp(stored_id) if stored_id else None
                stored = _stored_replay_events(shown, lazy, live=True, no_row=not stored_id)
            with ExitStack() as attempt:
                if rowless:
                    recorded = locked_call(
                        self._state_lock, self._enter_run_snapshot, attempt, source, key, conn_id,
                        tab_id,
                    )
                else:
                    recorded = attempt.enter_context(
                        self.printer.replay_snapshot(key, conn_id, recording, tab_id),
                    )
                if recorded is not None and (
                    recorded or stamp is None or stamp == _task_events_stamp(stored_id)
                ):
                    snapshot.enter_context(attempt.pop_all())
                    return recorded, stored, row

    def _enter_run_snapshot(
        self, snapshot: ExitStack, source: AgentState, key: str, conn_id: str, tab_id: str,
    ) -> list[dict[str, Any]] | None:
        """Under ``_state_lock``: enter the replay snapshot of *source*'s run on *snapshot*.

        For a replay without a row that attached to a run with no
        recording yet: its transcript is what the run has recorded, and
        a run attached to in its setup records under its row id once it
        has one, not under the provisional key of the attach.  The
        recording is therefore looked up under the key the run has now,
        in the hold the printer bridge re-keys the state under: the run
        records nothing under a new key before that re-key, so every
        event is in the snapshot or sent after the replay.  Looked up
        under the attach's key, what the run recorded between its row's
        allocation and the snapshot was in neither.

        Args:
            snapshot: The stack the snapshot is entered on; the caller
                runs the replay inside it, outside the lock.
            source: The run the tab was attached to.
            key: The key the caller read the run's row and stored
                transcript under.
            conn_id: The connection a scoped replay is sent to, or ``""``.
            tab_id: The tab the replay is stamped with: an unscoped
                replay reaches only the local peers that can show it.

        Returns:
            The snapshot's display events; ``None``, with nothing
            entered, when the run has another key than *key* by now
            (the caller reads again under that one).
        """
        if source.task_id != key:
            return None
        return snapshot.enter_context(
            self.printer.replay_snapshot(key, conn_id, tab_id=tab_id),
        )

    def _announce_or_end_subagent_tab(
        self,
        tab_id: str,
        subagent_info: dict[str, object],
        result: dict[str, Any],
        rebound_state: AgentState | None,
        replay_scope: dict[str, Any],
        task_id: str,
    ) -> bool:
        """Answer a client asking for the sub-agent tab *tab_id* by name (``_replay_session``).

        A running sub-agent's tab is announced (``openSubagentTab``);
        a finished one has no tab, so the asking connection is told to
        close the one it holds and what the attach installed is dropped
        (:meth:`_end_subagent_view_locked`).  Sampled, decided and broadcast
        in ONE lock section, like ``_open_persisted_subagent_tabs``
        and ``_commit_replay_publication``: the sub-agent's release
        (``_release_run_state``) runs under this lock and its
        ``subagentDone`` follows, so no connection is told the
        sub-agent runs after its done signal.  A concurrent
        ``_close_tab`` of this tab runs its whole tail (mark closed,
        unsubscribe) under this same lock too, so it lands wholly
        before — the idempotent ``subscribe_tab`` here reinstalls the
        fan-out it removed, and the pin the close dropped with the
        tab's state is set again so the status and transcript fenced
        on it follow — or wholly after, closing the tab announced
        here.  Three separate sections let a close slip between the
        attach and this commit, leaving the tab open on the requesting
        client yet unsubscribed, its transcript frozen (conc1018
        H1-F1).  Scoped like the transcript: one window's fetch opens
        the tab in no other.

        Another replay's view of the tab installed since the attach
        owns it (:meth:`_subagent_view_kept_locked`): nothing is
        changed or sent then, as the status and transcript after
        this would not be (audit V4 F1, F2).

        Args:
            tab_id: The sub-agent's tab.
            subagent_info: The row's ``subagent`` extra.
            result: The replayed row.
            rebound_state: The live state the tab was attached to, if any.
            replay_scope: The replay's ``connId``/``replayId`` stamp.
            task_id: The task the replay pinned the tab to (the
                caller's ``bound_task``).

        Returns:
            True when the sub-agent runs and its tab was announced, so
            the caller delivers its status and transcript; False when
            the replay delivers nothing more: the sub-agent is over, or
            another replay owns the tab (nothing sent).
        """
        sub_task_id = str(result.get("task_id") or "")
        with self._state_lock:
            if not self._subagent_view_kept_locked(tab_id, task_id):
                return False
            if _subagent_is_done(sub_task_id):
                self._end_subagent_view_locked(tab_id, sub_task_id, replay_scope)
                return False
            if task_id:
                self._tab_opened_task_ids[tab_id] = task_id
            state = agent_state.find_by_tab(tab_id)
            if state is not None:
                state.frontend_closed = False
            if rebound_state is not None and rebound_state.running():
                self.printer.subscribe_tab(rebound_state.task_id, tab_id)
            self.printer.broadcast(
                self._subagent_announcement(
                    result,
                    _coerce_id(subagent_info.get("parent_task_id")) or "",
                    tab_id,
                    replay_scope,
                )
            )
        return True

    def replay_image(self, task_id: str, index: int) -> dict[str, Any] | None:
        """The *index*-th picture of *task_id*'s transcript, as its replays number them.

        A replay sends each embedded picture as a ``lazy`` handle
        (:func:`_lazy_replay_images`); the page asks for the picture
        by that handle when it comes into view.  The transcript is
        read where the replay read it: the printer's live recording
        while the task runs (the events table lags behind it), else
        the events table.

        Args:
            task_id: The task whose transcript holds the picture.
            index: The picture's ordinal in the transcript.

        Returns:
            The picture's ``images`` entry (``b64``, ``mime``, ``path``),
            or ``None`` when the task or the picture is unknown.
        """
        events: object = self.printer.peek_recording_for_task(task_id)
        if not events:
            result = _load_chat_events_by_task_id(task_id)
            events = result["events"] if result else []
        return _replay_image(events, index)

    def task_events_piece(
        self, task_id: str, seg: int, upto: int | None = None,
    ) -> list[dict[str, Any]]:
        """A piece of *task_id*'s lazily loaded transcript, asked for when its panel is opened.

        A lazy replay (:meth:`_replay_session`) leaves out the panels
        the page shows folded; the page asks for them by the handle of
        the panel the reader opens (``getTaskEvents``).  The transcript
        is read where the replay read it: the printer's live recording
        while the task runs, else the events table (up to the handle's
        ``upto``), of which only the piece's rows are loaded.

        Args:
            task_id: The task whose transcript holds the piece.
            seg: The ordinal of the ``summary`` call whose folded panels
                are asked for (its ``lazy.seg``); negative for the
                outline, which a finished task's Trajectory panel holds.
            upto: The handle's ``upto``: the ``seq`` of the last stored
                event of the transcript the handle was made for.

        Returns:
            The piece's events (:mod:`kiss.server.lazy_replay`); empty
            for an unknown task or summary.
        """
        source = lazy_replay.transcript(
            task_id, self.printer.peek_recording_for_task(task_id), upto,
        )
        piece = source.plan.outline(live=False) if seg < 0 else source.plan.segment(seg)
        return _lazy_piece_events(source, piece, task_id, upto)

    def _emit_pending_ask(self, tab_id: str) -> None:
        """Re-broadcast a still-pending ask-user question to *tab_id*.

        Session replays (``resumeSession``) repaint a tab's transcript
        but the ``askUser`` prompt is a live event: a client that
        connects or reloads while the tab's task is blocked inside
        ``ask_user_question`` would otherwise never see the question.
        Called after every ``task_events`` replay broadcast so such
        clients converge on the same modal every other client shows.
        The replay carries the ``questionId`` the question was asked
        with, so an answer from such a client reaches it.

        The pending state is resolved exactly like ``userAnswer``
        routing (:meth:`_resolve_user_answer_state`): the state
        launched from *tab_id* itself, else the state of any task the
        tab is subscribed to.  The broadcast happens under
        ``_state_lock`` — the same lock ``_deliver_user_answer`` holds
        while clearing ``pending_ask_question`` and broadcasting the
        answer's ``askUserDone`` — so the re-emitted ``askUser`` is
        ordered either strictly before that close (and closed by it)
        or strictly after the question was cleared (and not emitted at
        all), guaranteeing no client is left with a stale modal.

        Args:
            tab_id: Frontend tab id whose viewers should (re)show the
                modal.  The event is tabId-stamped, so every connected
                client mirroring the shared tab renders it.
        """
        if not tab_id:
            return
        with self._state_lock:
            state = self._resolve_user_answer_state(tab_id)
            if state is not None and state.ask_pending():
                self.printer.broadcast(
                    {
                        "type": "askUser",
                        "question": state.pending_ask_question,
                        "questionId": state.pending_ask_id,
                        "tabId": tab_id,
                    }
                )

    def _resolve_parent_tab_id_for_sub(
        self,
        *,
        parent_task_id: str | None,
        chat_id: str,
        sub_tab_id: str,
        sub_task_id: str = "",
    ) -> str:
        """Return the frontend tab id of the parent agent owning the
        sub-agent currently being opened on *sub_tab_id*.

        Used to populate ``parent_tab_id`` on the ``openSubagentTab``
        broadcast so the page can record the parent → child
        relationship that drives cascade-close (see ``closeTab`` in
        media/main.js, which walks ``parentTabId`` chains).  A blank
        return value breaks that cascade, so this helper tries every
        signal we have before giving up.

        Lookup order:

        0. **Tab-id suffix match.**  Every chat page names a sub-agent's
           tab ``f"{parent_tab_id}__sub_{task_id}"`` after the parent
           tab it was spawned under (``subagentTabIdFor`` in
           media/main.js), so a *sub_tab_id* ending in
           ``__sub_{sub_task_id}`` settles the parent: the prefix.
           This is the only tier that can name a parent which is
           itself a sub-agent (a nested fan-out's grandchild; the
           tiers below skip sub-agent states and would hand the
           grandchild to the top-level chat tab instead).  A finished
           ancestor has no tab, so the prefix is cut back to the
           nearest ancestor that still runs.  The ``task`` prefix of a
           parentless spawn means "no parent".

        Then, each tier skipping sub-agent states and the tabs of
        another user than *sub_tab_id*'s (somebody shown a sub-agent of
        a task that is shared with them has no tab of the task's user,
        and is told of none):

        1. **Task-id match.**  Scan
           the agent-state registry for a non-subagent state registered
           under *parent_task_id*.  This is the primary, unambiguous
           match.

        2. **Chat-id match.**  Sub-agents inherit ``chat_id`` from
           the parent (see ``agent_dispatch.inherit_from_parent``).
           Scan for non-subagent states whose ``chat_id`` matches.
           If exactly one such state exists, use it.  More than one
           is ambiguous — bail out so we don't pick the wrong tab.

        3. **Synthetic-tab-id parse.**  Sub-agent tab ids are
           generated as ``f"{parent_tab_id}__sub_{sub_task_id}"`` by
           :meth:`_open_persisted_subagent_tabs`.  Split on
           ``"__sub_"`` and, if the prefix matches a known
           non-subagent ``tab_id``, use it.

        If every tier fails, log a WARNING (silent ``""`` would
        manifest as the cascade-close bug from a downstream
        feature) and return ``""``.
        """
        suffix = f"__sub_{sub_task_id}" if sub_task_id else ""
        if suffix and sub_tab_id.endswith(suffix):
            prefix = sub_tab_id[: -len(suffix)]
            # A sub-agent can outlive its parent: it keeps its stable
            # tab id, and its tab hangs below the nearest live ancestor.
            while "__sub_" in prefix:
                ancestor, ancestor_task_id = prefix.rsplit("__sub_", 1)
                if not _subagent_is_done(ancestor_task_id):
                    break
                prefix = ancestor
            if prefix and prefix != "task":
                return prefix
        user = self.tab_user(sub_tab_id)
        with self._state_lock:
            if parent_task_id is not None:
                parent = agent_state.get(parent_task_id)
                if (
                    parent is not None and not parent.is_subagent and parent.tab_id
                    and self.tab_user(parent.tab_id) == user
                ):
                    return parent.tab_id

            non_sub_states = [
                st for st in agent_state.agent_states.values()
                if not st.is_subagent and st.tab_id and self.tab_user(st.tab_id) == user
            ]

            if chat_id:
                chat_matches = [
                    st for st in non_sub_states if st.chat_id == chat_id and st.tab_id != sub_tab_id
                ]
                if len(chat_matches) == 1:
                    return chat_matches[0].tab_id

            if "__sub_" in sub_tab_id:
                prefix = sub_tab_id.rsplit("__sub_", 1)[0]
                for st in non_sub_states:
                    if st.tab_id == prefix:
                        return st.tab_id

        logger.warning(
            "Could not resolve parent tab id for sub-agent "
            "(sub_tab_id=%r, parent_task_id=%r, chat_id=%r); "
            "cascade-close from parent will not reach this sub-tab.",
            sub_tab_id,
            parent_task_id,
            chat_id,
        )
        return ""

    def _subagent_announcement(
        self,
        row: dict[str, Any],
        parent_task_id: str,
        sub_tab_id: str,
        scope: dict[str, Any],
    ) -> dict[str, Any]:
        """Build the ``openSubagentTab`` event announcing a running sub-agent.

        The same for a tab the walk below its parent announces and for
        one a client asked for by name: a page titles the tab from
        every announcement of it.

        Args:
            row: The sub-agent's row from
                :func:`_load_subagent_rows_by_parent_task_id` (or the
                one :meth:`_replay_session` loaded by task id).
            parent_task_id: ``task_history.id`` of the parent task.
            sub_tab_id: The deterministic sub-agent tab id.
            scope: ``{"connId": ...}`` to address one connection, else
                empty.

        Returns:
            The event dict to broadcast.
        """
        return {
            "type": "openSubagentTab",
            "tab_id": sub_tab_id,
            "parent_tab_id": self._resolve_parent_tab_id_for_sub(
                parent_task_id=parent_task_id,
                chat_id=str(row.get("chat_id", "") or ""),
                sub_tab_id=sub_tab_id,
                sub_task_id=str(row["task_id"]),
            ),
            "description": str(row.get("task", "") or ""),
            "task_id": row["task_id"],
            # The task that started the sub-agent.  A replay announces
            # the sub-agents of the task it shows only: a client tells
            # by this which of its sub-agent tabs that replay names
            # (``askUnconfirmedSubagents`` in main.js).
            "parent_task_id": parent_task_id,
            "isSubagentTab": True,
            **scope,
        }

    def _open_persisted_subagent_tabs(
        self,
        *,
        parent_task_id: str,
        parent_tab_id: str,
        conn_id: str = "",
        replay_id: str = "",
        ancestors: frozenset[str] = frozenset(),
        root: tuple[str, str, str] | None = None,
        lineage: tuple[tuple[str, str], ...] = (),
    ) -> None:
        """Announce the running sub-agents below a parent tab and close the finished ones' tabs.

        A running child is attached and announced (``openSubagentTab``).
        No child transcript is sent: each announced tab gets a
        ``replay_deferred`` offer in place of its ``task_events``
        frame, and nothing is read from the events table.  A client
        fetches a child's transcript (a ``scoped`` resume of the
        sub-agent tab) when the user opens its tab.  A fan-out of
        about ninety sub-agents replayed in full on every resume of
        its chat kept the event loop sending some fifty megabytes per
        viewer for about twelve seconds, longer than another
        machine's request may wait for an answer.

        A finished child has no tab and nothing is attached for it:
        the walk sends its ``subagentDone``, which closes the tab a
        page that missed the finish still holds.  The walk goes on
        below every child, so a sub-agent that outlived its parent is
        still announced, under its nearest ancestor that runs
        (:meth:`_resolve_parent_tab_id_for_sub`).

        The sub-tab ids are deterministic
        (``f"{parent_tab_id}__sub_{sub_task_id}"``) so that clicking
        the same parent task twice in a row updates the existing
        sub-agent tabs in place instead of stacking duplicates — the
        page's ``openSubagentTab`` handler is idempotent on
        ``tab_id``.

        Whether a child runs is decided by :func:`_subagent_is_done`:
        presence in the agent-state registry under the sub-agent's own
        task id means its thread is still running.

        Args:
            parent_task_id: ``task_history.id`` of the parent task.
            parent_tab_id: Frontend tab id of the parent tab.  Used
                as the prefix for the deterministic sub-tab ids.
            conn_id: When non-empty, every frame of the walk is
                delivered only to this connection — the client whose
                replay of the parent tab the walk follows (see
                :meth:`_replay_session`).  The other clients opened
                these tabs from their own replay.  A reattached
                still-running sub-agent's live events keep fanning out
                to every viewer as before.
            replay_id: Echoed as ``replayId`` on every frame, as
                :meth:`_replay_session` does for the parent's.
            ancestors: Task ids already on the replay path.  A child that
                is also its own ancestor (a ``parent_task_id`` cycle in the
                history table) is skipped, or the descent would never end.
            root: ``(tab_id, chat_id, task_id)`` of the view the replay
                this walk belongs to gave its tab; ``None`` when that
                replay is unfenced.
            lineage: ``(tab_id, task_id)`` of each sub-agent tab between
                *root* and *parent_tab_id*.  A child is announced,
                offered and filled only while every tab above it still
                shows what the walk started from
                (:meth:`_walk_kept_locked`).
        """
        scope: dict[str, Any] = {"connId": conn_id} if conn_id else {}
        if replay_id:
            scope["replayId"] = replay_id
        ancestors = ancestors | {parent_task_id}
        for row in _load_subagent_rows_by_parent_task_id(parent_task_id):
            sub_task_id = str(row["task_id"])
            if sub_task_id in ancestors:
                continue
            sub_tab_id = f"{parent_tab_id}__sub_{sub_task_id}"
            path = (*lineage, (sub_tab_id, sub_task_id))
            # Sampled, decided and broadcast in one locked step: a
            # close or a finish (each recorded under this lock, see
            # ``_drop_tab_state`` and ``_release_run_state``) lands
            # wholly before or wholly after, so every connection gets
            # them in daemon order.
            with self._state_lock:
                if not self._walk_kept_locked(root, path):
                    # Another replay took the tab, or one above it,
                    # while the rows loaded (a chat replay bound it to
                    # a chat, a sub-agent replay pinned it to its
                    # task): its frames must be the last the tab
                    # receives, and nothing opens below it.
                    continue
                running = not _subagent_is_done(sub_task_id)
                if running:
                    self._attach_viewer_to_running_chat(
                        str(row.get("chat_id", "") or ""),
                        sub_tab_id,
                        task_id=sub_task_id,
                        is_subagent=True,
                    )
                    self.printer.broadcast(
                        self._subagent_announcement(
                            row,
                            parent_task_id,
                            sub_tab_id,
                            scope,
                        )
                    )
                else:
                    self._end_subagent_view_locked(sub_tab_id, sub_task_id, scope)
            if running:
                # Taken by another replay since the announcement: the
                # offer would fetch the child into that replay's tab.
                # Checked and sent in one locked step, like the
                # announcement: a chat takeover committing between the
                # two delivered its transcript before this offer, which
                # the page then installed over it (A18-4).
                with self._state_lock:
                    if not self._walk_kept_locked(root, path):
                        continue
                    self.printer.broadcast(
                        {
                            "type": "replay_deferred",
                            "tabId": sub_tab_id,
                            "chatId": str(row.get("chat_id", "") or ""),
                            "taskId": sub_task_id,
                            **scope,
                        }
                    )
                self._emit_pending_ask(sub_tab_id)
                # A child that finished since its announcement sent its
                # ``subagentDone`` before the announcement reached a
                # client still opening the tab: told again.  A tab
                # another replay took since shows that replay's view.
                # The tabs above are not asked: this one was announced
                # and still shows the child.
                with self._state_lock:
                    if _subagent_is_done(sub_task_id):
                        self._end_subagent_view_locked(sub_tab_id, sub_task_id, scope)
            # Descendants come after this child's announcement: a page
            # opens a sub-agent's tab only below an open parent.  The
            # id chain is kept below a finished child, which has no
            # tab: its live descendants must still reach this client.
            self._open_persisted_subagent_tabs(
                parent_task_id=sub_task_id,
                parent_tab_id=sub_tab_id,
                conn_id=conn_id,
                replay_id=replay_id,
                ancestors=ancestors,
                root=root,
                lineage=path,
            )

    def _live_task_named(self, named: str) -> AgentState | None:
        """Return the running state *named* names, or ``None``.

        A run is registered under a provisional key until its history
        row exists (``_cmd_run``), then under the row of the ``<task>``
        block it is in (between a sub-agent's blocks under a
        provisional key again), and keeps the client's run token
        (``client_run_token``) throughout.  A client that lost its
        connection names its run by the token or the provisional key
        (it saw no row), or by the last row it saw, which can be a
        finished block's: the run is then the one whose token made that
        row's id (:func:`kiss.server.task_runner._run_row_id`).  The
        state is returned, not its key: the worker re-keys it when it
        allocates a row, possibly before the caller attaches to it
        (:meth:`_attach_viewer_to_running_chat` takes the state and
        subscribes under its key of that moment).

        Args:
            named: The id a ``resumeSession`` named.
        """
        keys = _run_keys(named)
        with self._state_lock:
            states = agent_state.agent_states
            state = states.get(named) or next(
                (
                    s for s in states.values()
                    if s.client_run_token and _run_key(s.client_run_token) in keys
                ),
                None,
            )
            return state if state is not None and state.running() else None

    def _attach_viewer_to_running_chat(
        self,
        chat_id: str,
        new_tab_id: str,
        *,
        task_id: str | None = None,
        is_subagent: bool = False,
        replace_subscriptions: bool = False,
        live: AgentState | None = None,
        recovery: bool = False,
        publishing: bool = False,
    ) -> tuple[AgentState | None, str, list[dict[str, Any]] | None]:
        """Subscribe *new_tab_id* to a still-running agent state
        so its live agent's events ALSO flow to the newly opened tab —
        without stealing the stream from the original client.

        ``tab_id`` (frontend routing key) and ``chat_id`` (persistence
        key) are orthogonal: the source state is keyed by its task id,
        and the tab id and chat id are stored on the state.

        Matching strategy (two passes when *task_id* is given):

        1. Exact pass — when *task_id* is provided, the scan first
           tries to find a live state whose ``task_history_id``
           equals it.  This is what makes multi-view of running
           **sub-agents** work — sub-agents share their parent's
           ``chat_id`` but each carries a distinct
           ``task_history_id`` mirrored from its own ``task_history``
           row by :meth:`ChatSorcarAgent.run`.

        2. Fallback pass — if no exact task-id match is found (or
           *task_id* is ``None``), the scan matches any live state
           whose ``chat_id`` equals *chat_id* **and** which is not
           itself a sub-agent state (``is_subagent=False``).
           Excluding sub-agents from this pass guarantees that
           clicking the parent (or any regular task in the chat)
           never lands the viewer inside a sub-agent's stream by
           accident.

        Multi-viewer fan-out is implemented in the printer: the
        original agent state keeps owning the running task
        and the agent thread keeps tagging events with the original
        (source) tab id, while
        :meth:`JsonPrinter.subscribe_tab` registers
        *new_tab_id* as an additional viewer so every broadcast is
        duplicated with ``tabId=new_tab_id``.  This means BOTH the
        original client (if still connected) AND the freshly-opened
        client see the streaming events.

        Args:
            chat_id: The chat id of the task the user clicked in
                history.
            new_tab_id: The freshly allocated frontend tab id.
            task_id: When provided, only states whose
                ``task_history_id`` equals this id are eligible.
                Used by sub-agent multi-view to disambiguate from
                the parent (which shares ``chat_id``).
            is_subagent: Skip the chat-id fallback pass (sub-agent
                views must match by task id alone).
            replace_subscriptions: First drop every printer
                subscription/state of *new_tab_id* (a session replay
                rebinding the tab) EXCEPT its subscription to the
                resolved live task.  The tab is shared by every
                window, and a ``connId``-scoped replay re-sends the
                transcript to one window only: unsubscribing and
                re-subscribing the tab would let an event the task
                emits in between reach no window, so the other
                windows showing the tab would silently lose it.
            live: A running state the caller resolved already (a run
                with no row yet, named by its token or provisional key:
                :meth:`_live_task_named`; a recovering client's own
                run, which it may name by a finished row of it).  Taken
                ahead of the passes above while it still runs, under its
                key of this moment: the worker may have re-keyed it to
                its row id since the caller looked it up, and a lookup
                of the old key would miss the run.
            recovery: A ``daemon_client`` run re-attaching after a
                dropped connection, not a user asking for the tab: the
                subscription is kept headless (its copies go to local
                clients only, see :meth:`JsonPrinter.cleanup_tab`) when
                *new_tab_id* is the run's own tab and it shows on no
                surface (:meth:`_launching_tab_headless`), as the row
                allocation or a close left it.  Decided in the same
                hold as the subscription, the hold a close marks the
                tab closed under
                (:meth:`_drop_tab_state_locked`) and a reopen commits
                its publication under
                (:meth:`_commit_replay_publication`): the recovery
                lands wholly before or wholly after either, and the
                later one's mark stands.  A recovery is attached to the
                run it names (*live*, *task_id*) or to none: the
                chat-id pass would hand it another run of its chat,
                whose result the client would return as its own.
                Attached to none (its run is over), it leaves the
                tab's subscriptions alone: they are those of a run
                started in the tab since, which *replace_subscriptions*
                would cut off from every surface.
            publishing: The caller publishes *new_tab_id* and commits a
                new view of it after this call (``_replay_session``):
                the run to show is resolved and its recording taken,
                and nothing of the tab is changed.  The commit drops
                the tab's other subscriptions and subscribes it, under
                the lock that binds the view
                (:meth:`_commit_replay_publication`), or stands down
                for whoever took the tab since.  Subscribed here, the
                tab was sent the run while it showed the previous chat
                (A18-2), and stayed subscribed to it when the commit
                did not come.

        Returns:
            ``(source, source_task_id, recording)``: the live source
            state *new_tab_id* is now subscribed to, or with
            *publishing* is to view (``None`` when no
            matching live agent exists), the task id it was resolved
            under (``""`` when none; unlike ``source.task_id`` it does
            not change when a sequential run re-keys the state to its
            next subtask), and that task's recording list as read
            in the same lock hold (:meth:`JsonPrinter.subscribe_tab`,
            :meth:`JsonPrinter.recording_of`;
            ``None`` when there is none).  Callers that broadcast an
            optimistic ``status running=true`` for the attach re-check
            THIS state object's liveness afterwards
            (:meth:`_broadcast_viewer_running`) — the object survives
            the printer bridge's mid-run re-keying, which a task-id
            lookup would not.  A replay passes the recording to
            :meth:`JsonPrinter.replay_snapshot`, so the run stopping
            its recording or being cleaned up before the snapshot
            cannot drop events the tab missed.
        """
        if not new_tab_id:
            return None, "", None
        recording: list[dict[str, Any]] | None = None
        source: AgentState | None = None
        # One ``_state_lock`` section resolves the source AND rewires
        # the printer: the printer bridge re-keys a run to its
        # persisted id (and the runner then subscribes the launching
        # tab to it) under the same lock, so a cleanup run after the
        # release could keep an obsolete provisional id and drop the
        # fresh persisted-id subscription.  Lock order ``STATE_LOCK``
        # → printer locks; ``subscribe_tab``'s catch-up broadcast only
        # schedules sends, so nothing here blocks under the lock.
        with self._state_lock:
            # A tab follows only a run its user may read
            # (:meth:`_may_follow`), whichever way the run is found.
            if live is not None and live.running() and self._may_follow(new_tab_id, live):
                source = live
            if source is None and task_id is not None:
                candidate = agent_state.get(task_id)
                # ``running()`` counts a created-but-not-yet-started
                # worker as live: a task in the run-startup window is
                # real, and a viewer resuming its chat must attach to
                # it rather than be treated as opening a finished
                # session.
                if (
                    candidate is not None
                    and candidate.running()
                    and self._may_follow(new_tab_id, candidate)
                ):
                    source = candidate
            if source is None and chat_id and not is_subagent and not recovery:
                source = self._chat_run_for_tab_locked(chat_id, new_tab_id)
            source_task_id = source.task_id if source is not None else ""
            if publishing:
                # Read only: the caller's commit binds the tab.
                if source is not None:
                    recording = self.printer.recording_of(source_task_id)
                return source, source_task_id, recording
            headless = (
                recovery
                and source is not None
                and source.tab_id == new_tab_id
                and self._launching_tab_headless(new_tab_id, source)
            )
            if replace_subscriptions and not (recovery and source is None):
                self._printer_cleanup_tab(new_tab_id, source_task_id, headless=headless)
            if source is not None:
                recording = self.printer.subscribe_tab(
                    source_task_id,
                    new_tab_id,
                    headless=headless,
                )
                locked_call(
                    self.printer.delivery_lock,
                    self._emit_running_worktree,
                    source,
                    new_tab_id,
                )
        return source, source_task_id, recording

    def _chat_run_for_tab_locked(self, chat_id: str, tab_id: str) -> AgentState | None:
        """Under ``_state_lock``: the run of *chat_id* a viewer *tab_id* follows, if one is on.

        The tab's own run first: two tasks of one chat can run at once
        (the chat opened in two tabs, a run started in each), and a tab
        attached to its sibling's run instead of its own was reported
        neither running nor idle on a reconnect, since the optimistic
        status of a source the tab does not own is suppressed
        (:meth:`_viewer_owns_other_busy_run`).  Else a run of the chat
        the tab's user may read (:meth:`_may_follow`).  Never a
        sub-agent's, whose stream is its own tab's.
        """
        own = agent_state.find_by_tab(tab_id)
        if own is not None and own.chat_id == chat_id and not own.is_subagent and own.running():
            return own
        for state in agent_state.agent_states.values():
            if (
                state.chat_id == chat_id
                and not state.is_subagent
                and state.running()
                and self._may_follow(tab_id, state)
            ):
                return state
        return None

    @staticmethod
    def _admitted_since_locked(chat_id: str, source: AgentState | None, admissions: int) -> bool:
        """Under ``_state_lock``: whether the runs of *chat_id* changed since a replay attached.

        A replay reads the chat's run in one lock section
        (:meth:`_attach_viewer_to_running_chat`), where it also reads
        *admissions* (``agent_state.chat_admissions``), and acts on what
        it found there afterwards: its publication, its commit, its
        status and its transcript.  A run of the chat admitted in
        between is the one the tab follows, as the attach of a replay
        asked for now would find, or once it is over the chat's latest
        row: what the replay holds is the chat as it was before that
        run.  The count tells such a run also once it is over, which
        its state no longer does (``running()`` is false, and the state
        is unregistered when its tab starts another run).  It also
        counts a run its script took off the chat
        (``_put_run_on_chat_locked``): the run the replay read is then
        another chat's.  ``False`` while *source* runs on the chat: the
        tab follows it.

        Args:
            chat_id: The chat the replay bound the tab to.
            source: The live run the replay attached the tab to, if any.
            admissions: The runs of *chat_id* admitted at the attach.

        Returns:
            True when the replay must be done again to show the chat as it is.
        """
        if source is not None and source.running() and source.chat_id == chat_id:
            return False
        return agent_state.chat_admissions.get(chat_id, 0) != admissions

    def _past_its_attach_locked(
        self, chat_id: str, source: AgentState | None, admissions: int, attached_key: str,
    ) -> bool:
        """Under ``_state_lock``: whether *chat_id* is past the task a replay's transcript is of.

        The transcript is that of the task the replay found at its
        attach: its row, and the recording under *attached_key*.  The
        chat is past it once its runs changed (a run admitted since, the
        run attached to taken off the chat by its script:
        :meth:`_admitted_since_locked`), and once the run attached to
        has another key: its next ``<task>`` block has a row and a
        recording of its own, so what that block said before the tab
        was subscribed to it, or ahead of the transcript's place, is in
        no transcript of the attach's task (the tab showed the block
        without its beginning).

        Args:
            chat_id: The chat the replay bound the tab to.
            source: The live run the replay attached the tab to, if any.
            admissions: The runs of *chat_id* admitted at the attach.
            attached_key: The key *source* had at the attach; ``""``
                for a transcript read under the key the run has at its
                place (:meth:`_enter_run_snapshot`).

        Returns:
            True when the replay must be done again to show the chat as it is.
        """
        if source is not None and attached_key and source.task_id != attached_key:
            return True
        return self._admitted_since_locked(chat_id, source, admissions)

    def _emit_running_worktree(self, source: AgentState, tab_id: str) -> None:
        """Under ``delivery_lock``: tell *tab_id* the worktree *source*'s task works in.

        A running task broadcasts its ``worktree_created`` once, to the
        tabs watching it then, and never records it.  A tab attached
        later (a session replay, whose ``cleanup_tab`` dropped the
        tab's tracked worktree, or a new viewer) would resolve the
        transcript's relative file links and scope its source-control
        view against the main checkout until the task's closing
        ``worktree_done``.  The same event, built from the agent's
        current worktree, restores that tracking.

        Reading the worktree and broadcasting form one step under
        ``delivery_lock``, which the task's own ``worktree_created`` /
        ``worktree_result`` broadcasts take after the task changed its
        worktrees: the tab ends up tracking the task's latest
        worktree, never one a concurrent merge has just removed.

        Args:
            source: The running state *tab_id* was just subscribed to.
            tab_id: The attached tab.
        """
        agent = source.agent
        wt = None if agent is None else agent._wt
        if agent is None or wt is None:
            return
        self.printer.broadcast({
            "type": "worktree_created",
            "worktreeDir": str(wt.wt_dir),
            "worktreeWorkDir": str(agent._wt_work_dir_of(wt)),
            "branch": wt.branch,
            "tabId": tab_id,
        })

    def _viewer_owns_other_busy_run(
        self,
        tab_id: str,
        source: AgentState,
    ) -> bool:
        """True when *tab_id* currently owns a busy run other than *source*.

        Guard for the viewer-attach status broadcasts (audit0903 F3):
        a replay can be delayed past the point where the user starts a
        NEW run on the very tab that was attaching, and status events
        are not generation-qualified at the frontend — a stale
        ``running=true`` would overwrite the newer run's timer with
        the old task's ``startTs``, and a stale ``running=false``
        would kill its spinner/Stop button.  Must be called under
        ``_state_lock`` so the check is serialized against
        ``_cmd_run``'s state installation.

        Args:
            tab_id: The viewer tab about to receive a status event.
            source: The (old) task state the status event is about.

        Returns:
            ``True`` when the tab's current state is a different busy
            run — the status event must then be suppressed.
        """
        viewer_state = agent_state.find_by_tab(tab_id)
        return viewer_state is not None and viewer_state is not source and viewer_state.busy()

    def _broadcast_viewer_running(
        self,
        tab_id: str,
        source: AgentState,
        start_ts: int,
        chat_id: str = "",
        task_id: str = "",
    ) -> None:
        """Flip *tab_id* to running for the task it just attached to.

        Emitted optimistically right after
        :meth:`_attach_viewer_to_running_chat`.  The check-and-
        broadcast pair runs under ``_state_lock`` so it is serialized
        against ``_cmd_run`` installing a NEWER run on the same tab
        (audit0903 F3): once the tab owns a different busy run, this
        stale ``running=true`` — whose ``startTs`` is the OLD task's —
        is suppressed instead of overwriting the newer run's timer; a
        newer install that lands after this broadcast emits its own
        ``running=true`` afterwards and wins.

        The source-died correction lives in
        :meth:`_finalize_viewer_attach`, which ``_replay_session``
        calls AFTER delivering the transcript, so an attached viewer
        never ends on a bare status boolean (audit0903 F4).

        ``attached: true`` marks the broadcast as a viewer catching up
        on a run already going (a reload's replay, a history open) as
        opposed to a run starting: a phone folds its textbox for a
        STARTING run (``main.js`` ``justStarted``) and must not do so
        for a replay.

        Args:
            tab_id: The viewer tab that just attached.
            source: The live state returned by
                :meth:`_attach_viewer_to_running_chat`.
            start_ts: The task's start timestamp (ms epoch, 0 when
                unknown), echoed on the ``running=true`` broadcast.
            chat_id: The chat the replay bound the tab to (``""`` for
                a sub-agent view): the status is withheld once the tab
                shows another chat or task (:meth:`_tab_bound_to`);
                nothing is checked when *task_id* is empty too.
            task_id: The task the replay pinned (``""``: the chat's
                latest), part of the view checked.
        """
        with self._state_lock:
            if (chat_id or task_id) and not self._tab_bound_to(tab_id, chat_id, task_id):
                return
            if self._viewer_owns_other_busy_run(tab_id, source):
                return
            self.printer.broadcast(
                {
                    "type": "status",
                    "running": True,
                    "tabId": tab_id,
                    "startTs": start_ts,
                    "attached": True,
                }
            )

    def _broadcast_replay_status(
        self,
        tab_id: str,
        replay_scope: dict[str, Any],
        chat_id: str = "",
        task_id: str = "",
        recovery: bool = False,
        admissions: int | None = None,
        no_transcript: bool = False,
    ) -> None:
        """Settle *tab_id*'s running flag when its replay attached to nothing live.

        The page settles a tab's running flag only from ``status``
        events (a replay skips ``task_done``), so a replay that
        carries none leaves whatever flag the tab had — wrong for
        every client that was disconnected while the flag changed.
        A replay of a finished task (a history row, nothing live
        attached) used to carry no status: a tab that saw its task's
        ``running:true``, lost its connection and missed the task's
        end got the finished transcript while still marked running,
        kept a Stop button, and landed at the end of the transcript
        instead of on its task panel (``main.js``
        ``landOpenedTranscript``).  And a deferred replay
        (:meth:`_defer_replay`) of a tab whose own run the attach did
        not resolve (bound to a chat other than the run's) sent
        neither state, so a background tab's spinner stayed stale.

        The tab's OWNER decides, under ``_state_lock`` so the check is
        serialized against ``_cmd_run`` installing a run on the tab:
        a tab that owns a live run is told ``running:true`` again
        (``attached``, like :meth:`_broadcast_viewer_running`, so the
        page does not treat the re-send as a run starting; the run's
        own start stamp so the timer keeps counting from the same
        instant), any other tab ``running:false``.
        A worktree merge in progress on the tab is not a run: the page
        shows no spinner for it and ``_cmd_run`` refuses runs during
        it, so only ``running()`` — not ``busy()`` — withholds the
        idle status.

        Sent BEFORE a transcript so the page lands the replay with the
        flag settled, and stamped with the replay's scope (a
        connection-scoped ready replay stays scoped, a forwarded
        resume keeps its ``replayId``).

        Args:
            tab_id: The tab whose replay attached to nothing live.
            replay_scope: The ``connId`` / ``replayId`` stamps of the
                replay's frames.
            chat_id: The chat the replay bound the tab to (``""`` for
                a sub-agent view): the status is withheld once the tab
                shows another chat or task (:meth:`_tab_bound_to`);
                nothing is checked when *task_id* is empty too.
            task_id: The task the replay pinned (``""``: the chat's
                latest), part of the view checked.
            recovery: The replay answers a ``daemon_client`` run back
                from a dropped connection, whose run is over: the
                status is idle whatever the tab's owner does.  A run
                another client started in the tab since is not the
                recovering client's, which took ``running:true`` for
                its own run and waited for the other's end.
            admissions: The runs of *chat_id* admitted when the replay
                attached (``agent_state.chat_admissions``; ``None``:
                not checked).  A run admitted since has the tab
                replayed again (:meth:`_admitted_since_locked`), and
                nothing is sent here: told idle, the page took the
                frame for that run's end.
            no_transcript: The replay read the tab's chat and found no
                task to show (:meth:`_replay_session`, nothing to
                replay): an idle status says so with
                ``latestTaskId: ""``, as the ``replay_deferred`` offer
                of such a chat does (:meth:`_defer_replay`).  The page
                keeps a restored chat blank until it knows whether the
                chat has a task, and shows its welcome block at that
                word (``showTasklessChat`` in main.js) instead of
                waiting for a transcript.  Not said of a tab whose
                owner runs.
        """
        with self._state_lock:
            if (chat_id or task_id) and not self._tab_bound_to(tab_id, chat_id, task_id):
                return
            if (
                admissions is not None
                and chat_id
                and self._admitted_since_locked(chat_id, None, admissions)
            ):
                return
            owner = None if recovery else agent_state.find_by_tab(tab_id)
            status: dict[str, Any] = {
                "type": "status",
                "running": False,
                "tabId": tab_id,
                **replay_scope,
            }
            if owner is not None and owner.running():
                status["running"] = True
                status["startTs"] = owner.run_start_ms
                status["attached"] = True
            elif no_transcript:
                status["latestTaskId"] = ""
            self.printer.broadcast(status)

    def _finalize_viewer_attach(
        self,
        tab_id: str,
        source: AgentState,
        replayed_events: list[dict[str, Any]],
        events_payload: dict[str, Any],
        session: dict[str, Any] | None = None,
        chat_id: str = "",
        task_id: str = "",
        lazy: bool = False,
    ) -> None:
        """Correct *tab_id*'s status when *source* died during the attach.

        ``_replay_session`` resolves the live task under
        ``_state_lock``, subscribes the viewer and replays the
        transcript — with the lock released between the steps.  The
        task can finish inside that window: its end-of-run fan-out
        (``_TaskRunnerMixin._broadcast_status_end_to_viewers``) reads
        the subscriber map BEFORE the subscription lands, so nothing
        would ever send this tab ``running=false`` and its spinner
        (and follow-up input routed as ``appendUserMessage`` against a
        finished task) would survive the dead task forever.

        Called AFTER the replay's ``task_events`` broadcast, this
        re-checks the source OBJECT under the lock (the printer bridge
        re-keys states mid-run, so a key lookup could misread a live
        task as finished) and corrects the viewer.  When the
        transcript it just replayed predates the death — no terminal
        ``result`` event in it — the live recording is re-snapshot and
        re-broadcast first, so the terminal result reaches the viewer
        BEFORE the corrective ``running=false`` and the viewer never
        ends with only status booleans (audit0903 F4).  An end that
        commits after this re-check necessarily runs with the
        subscription already registered, so the normal fan-out
        delivers both the result and the terminal status.

        The re-snapshot is built like the replay (bounded by
        :func:`_bound_replay_events`, row-derived events added by
        :func:`with_synthesized_events`) and only once the source is
        seen dead, outside the lock: a long transcript must neither
        exceed the client's frame limit nor stall every
        ``_state_lock`` taker while it is copied and coalesced.  Its
        broadcast and the correction share one critical section that
        re-checks the source (:meth:`_correct_ended_viewer`).

        Both the snapshot and the correction are suppressed when the
        tab meanwhile owns a DIFFERENT busy run (audit0903 F3): the
        newer run's own lifecycle broadcasts are authoritative for
        the tab.

        Args:
            tab_id: The viewer tab that attached.
            source: The state the viewer attached to.
            replayed_events: The events the replay just delivered.
            events_payload: The replay's ``task_events`` payload minus
                ``events`` and what waits in the chat — reused for the
                corrective terminal snapshot so both broadcasts describe
                the same task/chat/tab and reach the same connections (a
                ``connId``-scoped replay stays scoped).
            session: The session row the replayed transcript came
                from; ``None`` for a deferred replay
                (:meth:`_defer_replay`), which sent no transcript and so
                has no terminal result to re-send — only the status is
                corrected.
            chat_id: The chat the replay bound the tab to (``""`` for
                a sub-agent view): the correction is withheld once the
                tab shows another chat or task (:meth:`_tab_bound_to`),
                whose own replay describes its state; nothing is
                checked when *task_id* is empty too.
            task_id: The task the replay pinned (``""``: the chat's
                latest), part of the binding checked.
            lazy: The replay sent the transcript's outline
                (:meth:`_replay_session`); so does the re-snapshot.
        """
        terminal: list[dict[str, Any]] = []
        if session is not None and not any(ev.get("type") == "result" for ev in replayed_events):
            with self._state_lock:
                if source.running() or self._viewer_owns_other_busy_run(tab_id, source):
                    return
            events = _replay_events(
                session,
                self.printer.peek_recording_for_task(source.task_id),
                str(source.task_id or ""),
                lazy,
                live=True,
            )
            if any(ev.get("type") == "result" for ev in events):
                terminal = events
        correction = (tab_id, source, events_payload, terminal, chat_id, task_id)
        if terminal:
            locked_call(TASK_USAGE_LOCK, self._correct_ended_viewer, *correction)
        else:
            self._correct_ended_viewer(*correction)

    def _correct_ended_viewer(
        self,
        tab_id: str,
        source: AgentState,
        events_payload: dict[str, Any],
        terminal: list[dict[str, Any]],
        chat_id: str,
        task_id: str,
    ) -> None:
        """Send *tab_id* the *terminal* transcript, if any, and ``running=false``.

        The correction of :meth:`_finalize_viewer_attach`, which
        describes the arguments: nothing is sent while *source* runs,
        or once the tab shows another view or owns another busy run.
        With a *terminal* transcript the caller holds
        ``TASK_USAGE_LOCK`` (taken before ``_state_lock``, as a charge
        takes the two), and the transcript gets the totals of the
        ended run's row, read in that hold (:func:`_ending_with_row_totals`):
        a late charge of the row is over before it, and in those
        totals, or begins after it and what it sends follows the
        transcript.  (Sent as recorded, the transcript replaced totals
        the tab had been sent with the ones the run ended with.)  The
        row is that of *source*'s key, which *terminal* was recorded
        under: the replay names none for a run it attached to before
        the run had its row.  The transcript's frame says what waits in
        its chat, as the replay's did (:meth:`_waiting_marks`): read
        behind a place of the frame's own in the send queues, it is what
        waits where the frame is sent.  (Sent with the replay's list,
        the frame put back a message that was answered since.)
        """
        with ExitStack() as place:
            if terminal:
                terminal = _ending_with_row_totals(terminal, _task_row(source.task_id))
                place.enter_context(
                    self.printer.replay_snapshot(
                        "", events_payload.get("connId", ""), tab_id=tab_id,
                    ),
                )
                events_payload = {
                    **events_payload,
                    **self._waiting_marks(self._tab_viewer(tab_id), events_payload["chat_id"]),
                }
            with self._state_lock:
                if (chat_id or task_id) and not self._tab_bound_to(tab_id, chat_id, task_id):
                    return
                if source.running() or self._viewer_owns_other_busy_run(tab_id, source):
                    return
                if terminal:
                    self.printer.broadcast({**events_payload, "events": terminal})
                self.printer.broadcast(
                    {
                        "type": "status",
                        "running": False,
                        "tabId": tab_id,
                    }
                )

    def _waiting_marks(self, viewer: access.Viewer, chat_id: str) -> dict[str, Any]:
        """Return what a ``task_events`` frame says waits in chat *chat_id* for *viewer*.

        The messages written with ask that wait in the chat, as far as
        they are *viewer*'s to see (``writeRequests``): a frame without
        them says that none waits.  Blocking, as :meth:`_waiting_writes` is.
        """
        waiting = self._waiting_writes(viewer, chat_id)
        return {"writeRequests": waiting} if waiting else {}

    def _get_adjacent_task(
        self,
        chat_id: str,
        task_id: str | None,
        direction: str,
        tab_id: str = "",
        *,
        view: tuple[str, str] | None = None,
        conn_id: str = "",
        lazy: bool = False,
    ) -> None:
        """Send events for the adjacent task in the same chat session.

        The reply goes to the connection that asked and names the task
        it is adjacent to (``adjacent_to``): each surface showing the
        tab holds its own stretch of the chat's thread, and a neighbour
        spliced where another surface's stretch ends would leave the
        tasks in between unreachable there.  A page that gets the reply
        anyway (a machine's frames are relayed to every client of the
        forwarding daemon) drops it unless its thread ends on that task.
        Like a ``task_events`` replay it carries the row's ``extra``:
        the span it records is the time the Task Info line shows for
        the neighbour.

        The history read runs outside ``_state_lock``; another surface
        can resume a different chat (or task) into the same tab
        meanwhile, and a page that does not check ``adjacent_to`` would
        splice the old chat's neighbour into
        the rebound tab (audit V5 F3).  The tab's committed view (chat
        view and task pin) is captured before the read and re-checked
        under ``_state_lock`` before the broadcast, in the same lock
        section, so a rebind lands wholly before (the reply is
        dropped) or wholly after (its own frames follow the reply).
        The caller resolved *chat_id* from the tab under an earlier
        hold of the lock: a tab that shows another chat by the time
        the view is captured was rebound in between, and the view
        would fence the new chat's reply while the read is the old
        chat's, so the request is dropped then too.  The same holds
        for the task pin (review 2026-11-04 R2): the command captures
        the view in the hold that resolved the chat and passes it as
        *view*, and a tab whose view moved since (another task of the
        chat selected) is dropped before the read, so the fence and
        the read always describe one selection.

        Args:
            chat_id: The string chat session identifier.
            task_id: DB row id of the current task (used as timestamp
                reference).  Using the row id (rather than the task
                text) makes navigation unambiguous when the same task
                description appears multiple times in a chat.
            direction: ``"prev"`` or ``"next"``.
            tab_id: Frontend tab identifier used to route the event.
            view: The tab's view (:meth:`_tab_view_locked`) captured
                in the lock hold that resolved *chat_id*; ``None``
                captures it here.
            conn_id: Connection that asked (``""`` reaches all).
            lazy: The page loads transcripts in pieces: the neighbour
                is sent as a finished task is (:meth:`_replay_session`).
        """
        with self._state_lock:
            shown = self._tab_chat_id_locked(tab_id)
            if shown and shown != chat_id:
                return
            current = self._tab_view_locked(tab_id)
            if view is None:
                view = current
            elif view != current:
                return
        # A task the tab's user may not read is stepped over.
        result = _get_adjacent_task_by_chat_id(
            chat_id, task_id, direction, with_events=not lazy,
            visible=access.visible_tasks_sql(self._tab_viewer(tab_id)),
        )
        event: dict[str, Any] = {
            "type": "adjacent_task_events",
            "direction": direction,
            "adjacent_to": task_id or "",
            "task": result["task"] if result else "",
            "task_id": result["task_id"] if result else None,
            "events": (
                _replay_events(result, result["events"], str(result["task_id"] or ""), lazy)
                if result
                else []
            ),
            "extra": _extra_for_replay(result.get("extra", "")) if result else "",
            "tabId": tab_id,
        }
        with self._state_lock:
            if self._tab_view_locked(tab_id) != view:
                return
            self._broadcast_to_conn(event, conn_id)
