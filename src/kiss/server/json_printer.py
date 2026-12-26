# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared browser UI components for KISS agent viewers.

The printer is **task-centric**: every piece of per-stream state
(recordings, usage offsets, bash buffering, persistence) is keyed by
``task_id`` rather than by the frontend tab id.  Multiple browser tabs
viewing the same task subscribe to the task's event stream via
``_subscribers[task_id] -> {tab_id, ...}``.

The agent thread sets ``_thread_local.task_id`` once its
``task_history.id`` has been allocated; from that point every
``broadcast()`` is recorded under the task id, persisted under the task
id, and fanned out to every subscriber tab (each copy stamped with its
own ``tabId``).  Events with an explicit ``tabId`` already set on the
payload are treated as "system" events targeted at a specific tab and
are forwarded directly without recording or persistence.
"""

import base64
import json
import logging
import operator
import os
import re
import stat
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any, Self, TypeVar

from kiss.agents.sorcar.persistence import (
    MAX_EVENT_ROW_CHARS,
    _queue_chat_event,
    usage_totals_event,
)
from kiss.core import singularity, step_interrupt, stop_signal, user_context
from kiss.core.locked import locked_call
from kiss.core.models.model import Attachment
from kiss.core.printer import (
    Printer,
    bash_status_lines,
    cost_fields,
    event_cost,
    extract_extras,
    extract_path_and_lang,
    parse_result_yaml,
    truncate_result,
)
from kiss.core.tool_interrupt import call_without_injection
from kiss.server import access, agent_state

logger = logging.getLogger(__name__)

_OffsetT = TypeVar("_OffsetT", int, float)

#: How many finished task ids are remembered so a late write cannot
#: resurrect their per-task state.  Bounded, so the guard itself can
#: never grow without limit.
_CLOSED_TASK_MEMORY = 256

_DISPLAY_EVENT_TYPES = frozenset(
    {
        "clear",
        "thinking_start",
        "thinking_delta",
        "thinking_end",
        "text_delta",
        "text_end",
        "tool_call",
        "tool_result",
        "system_output",
        "result",
        "system_prompt",
        "prompt",
        "task_done",
        "task_error",
        "task_stopped",
        "task_interrupted",
        "followup_suggestion",
        # The finished ``/ask`` side-channel answer, delivered into
        # the OWNER task's transcript (``commands._broadcast_ask_answer``).
        "ask_answer",
        "autocommit_done",
        "warning",
        # Persisted so replays repopulate the chat header's tokens/cost
        # metrics: without it a transcript reloaded mid-run (or after a
        # stop/error, when no ``result`` event exists) shows only the
        # step count in the status row.
        "usage_info",
        # One per model call (``KissAgent._print_llm_call``): the call's
        # own model, tokens, USD cost and duration.  Persisted so the
        # autorouter can read observed per-call prices back from the
        # events table and replays show the cost under each thoughts
        # panel.
        "llm_call",
        # Persisted so replays repopulate the shared task panel's
        # settings info (model, parallel mode, budget,
        # start time, chat / task / parent ids); broadcast once per
        # run by ``ChatSorcarAgent.run``.
        "task_settings",
        # The framework's own records (``RECORD_EVENT_TYPES``): what a
        # compaction removed, what the provider cleared from the context
        # before a call, what each finish-gate stage found and cost.
        # Persisted so the event log answers cost and
        # gate questions without the agent's trajectory file.
        "compaction",
        "context_edits",
        "gate_stage",
        # A message typed into the running task stopped waiting for the
        # agent: it was read (``drain_pending_user_messages``) or the
        # user deleted it (``commands._cmd_delete_steer_message``).
        # Persisted so a replay leaves the message's panel as the live
        # page did: without its buttons, or gone.
        "steer_settled",
        # The user rewrote a message that still waited for the agent
        # (``commands._cmd_edit_steer_message``).  Persisted so a
        # replay shows the message's panel with the text the agent read.
        "steer_edited",
        # What a task's prompt was sent with (``sent_file_previews``),
        # recorded once the task has its row
        # (``TaskRunner._on_run_task_id_allocated``).  Persisted so a
        # replay shows the files in the task's panel as the live page
        # did.
        "attachments",
    }
)

RECORD_EVENT_TYPES = frozenset({"compaction", "context_edits", "gate_stage"})
"""Event types whose keyword fields are broadcast and persisted as they are."""


def _jsonable(value: Any) -> Any:
    """Return *value* as JSON can carry it (numbers, strings, bools, None; else its ``str``)."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return str(value)

#: Event types that, when broadcast WITH an explicit ``tabId`` AND a
#: ``taskId``, are still recorded into that task's in-memory recording
#: and persisted into its ``events`` rows (a tabId-stripped copy, filed
#: under the event's own ``taskId`` — see
#: :meth:`JsonPrinter._keep_tab_stamped_task_event`).  Every other
#: tabId-stamped event is a transient targeted broadcast.  These are the
#: events a task's transcript must keep although they are emitted from
#: outside the task's own thread: the ``/ask`` prompt echo
#: (``commands._echo_injected_prompt``) and tab-targeted ``result``
#: events (``task_runner._broadcast_failure_result``).  The ``/ask``
#: reply (``commands._broadcast_ask_answer``) is not one of them: it
#: carries a ``taskId`` alone (routed by that task's viewers and filed
#: by :meth:`JsonPrinter._persistence_task_id`).
TAB_STAMPED_TASK_EVENT_TYPES = frozenset({"prompt", "result"})

#: Image formats the chat page renders inline in a tool's event
#: panel (as ``data:`` URIs, so replays keep working after the file —
#: often inside a discarded worktree — is gone).
_IMAGE_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
}
#: The types of those formats: a picture a message was sent with is
#: embedded in the transcript when it has one of them
#: (``JsonPrinter.sent_file_previews``).
_INLINE_IMAGE_MIMES = frozenset(_IMAGE_MIME_BY_EXT.values())

#: At most this many images are embedded per ``tool_result`` event, and
#: only files up to this size — the events are persisted per task, so
#: a tool result naming dozens of screenshots must not balloon the DB.
_MAX_RESULT_IMAGES = 3
_MAX_RESULT_IMAGE_BYTES = 2 * 1024 * 1024

#: Cap on the TOTAL base64 image payload embedded across one task's
#: events.  Replays send a task's whole event list in a single frame
#: capped at ``MAX_REPLAY_FRAME_BYTES`` (16 MiB), so unbounded
#: per-event embedding would make an image-heavy task's history
#: unloadable.  12 MiB leaves ample room
#: for the textual events sharing the frame.
_MAX_TASK_IMAGE_B64_BYTES = 12 * 1024 * 1024

#: Cap on the base64 image payload ONE sent message embeds in its
#: event (``JsonPrinter.sent_file_previews``).  The event is one row
#: of the ``events`` table, and a replay does not load a row longer
#: than ``persistence.MAX_EVENT_ROW_CHARS`` (4 MiB): 3 MiB holds one
#: picture of the largest size embedded and leaves the row 1 MiB for
#: the message's text and the names of its files.
_MAX_SENT_IMAGES_B64_BYTES = 3 * 1024 * 1024
#: The part of that row kept for what a sent message's event, or a tool
#: result's, is given after its pictures: the keys of their lists, the
#: task's id and the flag of a message that waits.
_SENT_EVENT_REST_CHARS = 1024


def _row_chars(item: dict[str, Any]) -> int:
    """The characters *item* adds to an event's row as one more entry of a list."""
    return len(json.dumps(item)) + 2


#: Cap on the ``system_output`` text one tool call streams to the
#: transcript.  The Bash tool streams its raw output (the agent's own
#: copy is cut at ``max_output_chars`` separately), so a ``cat`` of a
#: large file used to land in the events table as a single event of
#: tens of megabytes that every later replay of the chat re-read, re-
#: serialized and re-sent.  Beyond the cap the stream is dropped with
#: one marker line; the tool result (capped by ``truncate_result``)
#: still shows the output's head and tail.
MAX_SYSTEM_OUTPUT_CHARS = 200_000
SYSTEM_OUTPUT_CAP_MARKER = (
    "\n... [output truncated: more than 200 KB streamed; "
    "the tool result below keeps its head and tail] ...\n"
)


#: A file counts as "generated by this tool call" when its mtime is no
#: older than the call's ``tool_call`` broadcast minus this slack
#: (clock skew, files finalized a moment before the event was stamped).
_RESULT_IMAGE_RECENCY_SLACK_SECS = 5.0
#: Fallback recency window for result paths seen without a preceding
#: ``tool_call`` (e.g. third-party message routes).
_RESULT_IMAGE_FALLBACK_WINDOW_SECS = 60.0

#: Path-looking tokens ending in a known image extension.  Quote and
#: bracket characters terminate a token so ``(tmp/plot.png)`` and
#: markdown ``![...](x.png)`` yield the bare path; an optional drive
#: prefix keeps ``C:\shots\x.png`` whole; the trailing lookahead
#: rejects longer names like ``x.png.bak`` while still accepting a
#: sentence-ending period (``Saved output.png.``).
#:
#: The leading lookbehind (``not preceded by a token character``) pins
#: every match attempt to the START of a token, which makes the scan
#: linear in the text size.  Without it the engine attempted a match
#: at every offset inside a token and backtracked to the token's end
#: each time — quadratic — and a tool result containing one long
#: unbroken token (``media/vosk.js`` embeds a 5.77 M-char base64
#: blob) pinned the GIL for hours, freezing the whole server process
#: (2026-09-12 outage).  Semantics are unchanged: a token's longest
#: valid image suffix is found from its first character either way.
_IMAGE_PATH_RE = re.compile(
    r"(?<![^\s\"'`<>|:;,()\[\]{}])"
    r"(?:(?<![\w.-])[A-Za-z]:[\\/])?[^\s\"'`<>|:;,()\[\]{}]+"
    r"\.(?:png|jpe?g|gif|webp|bmp|svg)(?![\w-]|\.[\w-])",
    re.IGNORECASE,
)

#: Quoted image paths, which may contain spaces (``saved to "/home/A
#: User/shot.png"``).  Scanned before the bare-token pass, and their
#: spans are blanked out of the text so the bare pass cannot re-match
#: a truncated tail of the same path.
_QUOTED_IMAGE_PATH_RE = re.compile(
    r"[\"']([^\"'\n]+\.(?:png|jpe?g|gif|webp|bmp|svg))[\"']",
    re.IGNORECASE,
)


def _extract_image_path_candidates(text: str) -> list[str]:
    """Return image-file paths mentioned in *text*, deduplicated.

    Quoted paths (which may contain spaces) are collected first, then
    bare path tokens from the remaining text.  Protocol-relative URL
    leftovers (``//host/x.png`` — the colon of ``https://`` terminates
    the bare token) are dropped; other non-existent candidates are
    filtered later, when the caller opens them.

    Args:
        text: Arbitrary tool-result text to scan.

    Returns:
        The unique path candidates, quoted mentions first, each group
        in first-mention order.
    """
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []

    def _add(candidate: str) -> None:
        if candidate.startswith("//") or candidate in seen:
            return
        seen.add(candidate)
        out.append(candidate)

    for match in _QUOTED_IMAGE_PATH_RE.finditer(text):
        _add(match.group(1))
    remaining = _QUOTED_IMAGE_PATH_RE.sub(" ", text)
    for match in _IMAGE_PATH_RE.finditer(remaining):
        _add(match.group(0))
    return out


def _read_fresh_image(path: Path, cutoff: float, limit: int) -> bytes | None:
    """Return the bytes of the image file at *path* when it may be embedded.

    One descriptor serves the checks and the read, so the file checked
    is the file read: it is opened without blocking (a plain ``open``
    of a writer-less FIFO never returns), must be a regular file
    modified since *cutoff*, and the size limit is applied to the bytes
    read too, not only to a size the file may have outgrown since: a
    file already too large is not read.

    Args:
        path: The resolved candidate path.
        cutoff: The oldest modification time that still counts as
            written by the tool call.
        limit: The most bytes the image may have.

    Returns:
        The file's bytes; ``None`` when it is not a regular file, is
        older than *cutoff*, is empty or exceeds *limit*.

    Raises:
        OSError: The file cannot be opened or read.
    """
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_mtime < cutoff or st.st_size > limit:
            return None
        with open(fd, "rb", closefd=False) as f:
            data = f.read(limit + 1)
    finally:
        os.close(fd)
    return data if 0 < len(data) <= limit else None


def stamp_event_ts(event: dict[str, Any]) -> None:
    """Stamp *event* with its wall-clock emission time, in place.

    Adds a ``ts`` field (ms since the epoch) when the event does not
    already carry one, so live transports, in-memory recordings, and
    the persisted DB rows all agree on WHEN the event happened and the
    chat page can render the
    compact per-panel timestamp badge — including on replays, which
    keep the original stamp.

    Args:
        event: The event dictionary to stamp (mutated in place).
    """
    if "ts" not in event:
        event["ts"] = int(time.time() * 1000)


NAMED_TAB_FIELDS = {
    "new_tab": "parent_tab_id", "openSubagentTab": "tab_id", "subagentDone": "tab_id",
}
"""The field in which an event stamped with no tab names the chat tab it is for.

A sub-agent's tab is announced under its parent's tab (``new_tab``) and
opened and ended by its own id.  Such an event goes to the browsers and
the daemon-link peers of the named tab's user only, as an event stamped
with the tab goes to that user's browsers (``WebPrinter.broadcast``).
"""


def named_tab(event: dict[str, Any]) -> str:
    """Return the chat tab *event* names without being stamped with it (``""``: none)."""
    tab_id = event.get(NAMED_TAB_FIELDS.get(str(event.get("type")), ""))
    return tab_id if isinstance(tab_id, str) else ""


def _coalesce_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive delta events of the same type to reduce storage size.

    Consecutive thinking_delta, text_delta, and system_output events are
    combined by concatenating their ``text`` fields.  An event whose
    ``text`` is not a string (junk in a stored transcript) is kept apart.

    Args:
        events: List of event dicts to coalesce.

    Returns:
        A new list with consecutive same-type delta events merged.
    """
    if not events:
        return events
    result: list[dict[str, Any]] = []
    merge_types = ("thinking_delta", "text_delta", "system_output")
    # Texts of the run being merged into ``result[-1]`` (empty when
    # ``result[-1]`` cannot absorb a successor), joined once per run so
    # coalescing stays linear in the total text length.
    texts: list[str] = []
    for ev in events:
        t = ev.get("type", "")
        text = ev.get("text")
        if texts and t == result[-1].get("type") and isinstance(text, str):
            texts.append(text)
            continue
        if len(texts) > 1:
            result[-1] = {**result[-1], "text": "".join(texts)}
        result.append(ev)
        texts = [text] if t in merge_types and isinstance(text, str) else []
    if len(texts) > 1:
        result[-1] = {**result[-1], "text": "".join(texts)}
    return result


def _session_extra(session: dict[str, Any]) -> dict[str, Any] | None:
    """Return the parsed ``extra`` dict of a loader session, or ``None``.

    Args:
        session: A loader session dict whose ``extra`` is the JSON string
            synthesized by ``_row_to_extra_json``.
    """
    extra_raw = session.get("extra")
    if not isinstance(extra_raw, str) or not extra_raw:
        return None
    try:
        extra = json.loads(extra_raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return extra if isinstance(extra, dict) else None


def _usage_info_event_from_session(
    session: dict[str, Any],
) -> dict[str, Any] | None:
    """Synthesize the ``usage_info`` totals event from a task's row.

    A task whose transcript carries no ``usage_info`` / ``result``
    event (it was stopped or failed before its first usage event was
    recorded, or the events were lost) still has its spend in the
    ``task_history`` row; this builds the trailing totals event the
    live run would have broadcast so a replay shows that cost instead
    of nothing.

    Args:
        session: A loader session dict.

    Returns:
        The event dict, or None when the session has no task id, no
        parsable ``extra``, or neither cost nor tokens.
    """
    task_id = str(session.get("task_id") or "")
    extra = _session_extra(session)
    if not task_id or extra is None:
        return None
    try:
        cost = float(extra.get("cost") or 0.0)
        tokens = int(extra.get("tokens") or 0)
        steps = int(extra.get("steps") or 0)
    except (TypeError, ValueError, OverflowError):
        return None
    if cost <= 0 and tokens <= 0:
        return None
    return usage_totals_event(task_id, tokens, cost, steps)


def task_metrics_from_session(
    session: dict[str, Any],
) -> dict[str, Any] | None:
    """The run metrics of a task's ``task_history`` row, for a saved page.

    The web client's "Save chat" page prints, under every task, the
    rows of the Task Info line; its Tokens / Cost / Steps / Time rows
    come from the row (a transcript need not carry a usage event, and
    the task's end time is in no event at all).

    Args:
        session: A loader session dict (``_row_to_extra_json`` extra).

    Returns:
        ``{"tokens", "cost", "steps", "start_ts", "end_ts"}`` — the
        timestamps in epoch milliseconds, ``end_ts`` 0 while the task
        runs — or None when the session has no parsable ``extra``.
    """
    extra = _session_extra(session)
    if extra is None:
        return None
    try:
        return {
            "tokens": int(extra.get("tokens") or 0),
            "cost": float(extra.get("cost") or 0.0),
            "steps": int(extra.get("steps") or 0),
            "start_ts": int(extra.get("startTs") or 0),
            "end_ts": int(extra.get("endTs") or 0),
        }
    except (TypeError, ValueError, OverflowError):
        return None


def _task_settings_event_from_session(
    session: dict[str, Any],
) -> dict[str, Any] | None:
    """Synthesize a ``task_settings`` display event from a session dict.

    Tasks that ran before the ``task_settings`` event existed (or ran
    without a broadcasting printer) have no such event persisted, yet
    their settings live in the ``task_history`` row.  This builds the
    event the live run would have broadcast from the session dict the
    persistence loaders return (``{task, task_id, chat_id, events,
    extra}``), so replays and shares can repopulate the static task
    panel's settings info for every task.

    Args:
        session: A loader session dict.  ``extra`` is the JSON string
            synthesized by ``_row_to_extra_json``.

    Returns:
        The event dict, or None when *session* has no task id or its
        ``extra`` does not parse to a dict.
    """
    task_id = str(session.get("task_id") or "")
    extra = _session_extra(session)
    if not task_id or extra is None:
        return None
    settings: dict[str, Any] = {
        "model": str(extra.get("model") or ""),
        "work_dir": str(extra.get("work_dir") or ""),
        "is_parallel": bool(extra.get("is_parallel", False)),
        "chat_id": str(session.get("chat_id") or ""),
        "task_id": task_id,
    }
    try:
        start_ts = int(extra.get("startTs", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        start_ts = 0
    if start_ts > 0:
        settings["start_ts"] = start_ts
    try:
        max_budget = float(extra.get("max_budget", 0.0) or 0.0)
    except (TypeError, ValueError, OverflowError):
        max_budget = 0.0
    if max_budget > 0:
        settings["max_budget"] = max_budget
    sub = extra.get("subagent")
    parent_id = str(sub.get("parent_task_id") or "") if isinstance(sub, dict) else ""
    settings["is_subagent"] = bool(parent_id)
    if parent_id:
        settings["parent_task_id"] = parent_id
    # The user the task ran for, as the live event names it
    # (``ChatSorcarAgent._build_extra_payload``).
    user = str(extra.get("user") or "")
    if user:
        settings["user"] = user
    return {"type": "task_settings", "settings": settings, "taskId": task_id}


def with_synthesized_events(
    events: list[dict[str, Any]],
    session: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return *events* with the row-derived events a replay needs ensured.

    Used by every replay / share reply builder.  A leading
    ``task_settings`` event is prepended when the persisted stream
    carries none (:func:`_task_settings_event_from_session`), and a
    trailing ``usage_info`` totals event is appended when the stream
    carries neither a ``usage_info`` nor a ``result`` event but the row
    has a spend (:func:`_usage_info_event_from_session`).  One is appended
    too to a finished stream that ends on a lower cost, token or step
    count than the row's, or shows no cost at all
    (:func:`_row_totals_past_shown`): a killed task whose totals the
    orphan sweep raised past its last usage event
    (``persistence._floor_orphan_costs``), so the reopened chat shows
    the row's totals.  A ``result`` event earlier in the stream does not
    stand for the end of the task: a task that ran on after a
    ``finish(is_continue=True)`` has one from every session it closed.
    When nothing can be synthesized the list is returned unchanged.

    Args:
        events: The task's replay events (already coalesced or raw).
        session: The loader session dict the events came from.

    Returns:
        The events list, never None.
    """
    types = {ev.get("type") for ev in events}
    out = events
    if "task_settings" not in types:
        settings = _task_settings_event_from_session(session)
        if settings is not None:
            out = [settings, *out]
    usage = _usage_info_event_from_session(session)
    if usage is not None and types & {"usage_info", "result"}:
        usage = _row_totals_past_shown(events, session, usage)
    if usage is not None:
        out = [*out, usage]
    return out


def _row_totals_past_shown(
    events: list[dict[str, Any]], session: dict[str, Any], usage: dict[str, Any],
) -> dict[str, Any] | None:
    """Return the totals event that ends finished *session*'s replay on its row's totals.

    The page's header takes the cost, the tokens and the steps of each
    ``usage_info`` and ``result`` event that carries them, so a replay of
    *events* ends, for each of the three, on the last such event that
    sets it.  When the row (its totals event, *usage*) holds more than
    that in one of them, the event returned carries the higher of the
    row's and the shown figure for each, so it lowers none.  A stream no
    event of which carries a cost shows none, whatever the row spent (a
    result recorded without one, once the priced stub written ahead of
    it is gone: ``persistence._drop_disproved_stubs``), so it ends on the
    row's too.  ``None`` when the row exceeds nothing shown and for a
    running task (its events are still coming).
    """
    extra = _session_extra(session)
    try:
        finished = extra is not None and int(extra.get("endTs") or 0) > 0
    except (TypeError, ValueError, OverflowError):
        finished = False
    if not finished:
        return None
    shown: dict[str, float] = {}
    for event in reversed(events):
        for figure, value in _shown_totals(event).items():
            shown.setdefault(figure, value)
        if len(shown) == 3:
            break
    cost, tokens, steps = usage["cost_usd"], usage["total_tokens"], usage["total_steps"]
    if (
        "cost" in shown
        and cost - 1e-9 <= shown["cost"]
        and tokens <= shown.get("tokens", tokens)
        and steps <= shown.get("steps", steps)
    ):
        return None
    return usage_totals_event(
        usage["taskId"],
        max(tokens, int(shown.get("tokens", 0))),
        max(cost, shown.get("cost", 0.0)),
        max(steps, int(shown.get("steps", 0))),
    )


def _shown_totals(event: dict[str, Any]) -> dict[str, float]:
    """The header figures (``cost``, ``tokens``, ``steps``) that replayed *event* sets.

    What ``main.js`` does: a ``result`` sets its cost and its non-zero
    ``total_tokens`` and ``step_count``; a ``usage_info`` with
    ``total_tokens`` and a cost field sets those and its ``total_steps``;
    an older one is read from its text (``updateUsageMetrics``), where the
    tokens are the context's size and the steps the session's.
    """
    kind = event.get("type")
    if kind not in ("usage_info", "result"):
        return {}
    cost = event_cost(event)
    if kind == "result":
        # The page skips a result's zero counters.
        tokens, steps = event.get("total_tokens") or None, event.get("step_count") or None
    elif event.get("total_tokens") is not None and not (
        event.get("cost") is None and event.get("cost_usd") is None
    ):
        tokens, steps = event["total_tokens"], event.get("total_steps")
    else:
        text = str(event.get("text") or "")
        cost = _text_figure(text, _USAGE_TEXT_COST_RE)
        tokens = _text_figure(text, _USAGE_TEXT_CONTEXT_RE, _USAGE_TEXT_TOKENS_RE)
        steps = _text_figure(text, _USAGE_TEXT_STEPS_RE)
    figures = {"cost": cost, "tokens": tokens, "steps": steps}
    return {
        figure: float(value) for figure, value in figures.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _text_figure(text: str, *patterns: re.Pattern[str]) -> float | None:
    """The number captured by the first of *patterns* found in *text*, if any."""
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            return float(match.group(1).replace(",", ""))
    return None


_USAGE_TEXT_COST_RE = re.compile(r"Budget:\s*\$([0-9][\d,]*\.?\d*)")
_USAGE_TEXT_CONTEXT_RE = re.compile(r"Context:\s*(\d[\d,]*)/[\d,]+")
_USAGE_TEXT_TOKENS_RE = re.compile(r"Tokens:\s*(\d[\d,]*)/[\d,]+")
_USAGE_TEXT_STEPS_RE = re.compile(r"Steps:\s*(\d+)/\d+")


def _register_agent_task(agent: Any, key: str, chat_id: str) -> None:
    """Under ``STATE_LOCK``: register *agent*'s run under *key*, or re-key its pre-registered
    state."""
    state = agent_state.find_by_agent(agent)
    if state is None:
        sub_info = getattr(agent, "_subagent_info", None)
        parent_task_id: str | None = None
        if isinstance(sub_info, dict):
            parent_task_id = str(sub_info.get("parent_task_id") or "")
        state = agent_state.AgentState(
            key,
            agent=agent,
            tab_id=str(getattr(agent, "_tab_id", "") or ""),
            parent_task_id=parent_task_id,
            stop_event=stop_signal.get_thread_stop_event(),
            task_thread=threading.current_thread(),
            is_task_active=True,
        )
        helped = agent_state.get(parent_task_id)
        if helped is not None:
            # A helper of a task works for the order that task works for.
            state.sender = helped.sender
        agent_state.register(state)
    else:
        agent_state.rekey(state, key)
        state.is_task_active = True
        if state.stop_event is None:
            state.stop_event = stop_signal.get_thread_stop_event()
        if state.task_thread is None:
            state.task_thread = threading.current_thread()
    if chat_id:
        state.chat_id = chat_id


def _unregister_bridge_state(agent: Any, key: str) -> bool:
    """Under ``STATE_LOCK``: deactivate and drop *agent*'s state unless the server owns it.

    Returns:
        Whether a state the bridge created was dropped.
    """
    state = agent_state.get(key)
    if state is None or state.agent is not agent:
        state = agent_state.find_by_agent(agent)
    if state is None or state.server_owned:
        return False
    state.is_task_active = False
    state.task_thread = None
    agent_state.unregister(state.task_id, state)
    return True


class IdentifiedPrompt(str):
    """A user's prompt that remembers what its page stamped it with.

    The chat page stamps every prompt it sends (``submit``,
    ``appendUserMessage``) with a ``promptId`` and the daemon names it
    in each answer about that prompt (``promptIds``, see
    :func:`name_prompts`), so the page matches an answer to the prompt
    it is about instead of to a prompt that reads the same.  A message
    queued on a run (``AgentState.pending_user_messages``, and
    ``unattributed_prompt_echoes`` while its echo is owed) keeps its id
    by being one of these, and the re-run of several messages a
    finished run left undrained carries all of theirs.

    A ``<task>`` message sent while a task runs is a task of its own,
    run after that one, and its page may name the task its sender had
    loaded (``continueTaskId``, see ``TaskRunner._take_continued_task``).
    The task it starts remembers that one the same way
    (:func:`continued_task_of`): the first of its blocks, queued on
    ``AgentState.queued_followup_tasks``, or the whole message where
    it waits among the tab's messages to be the tab's next run.

    A prompt also remembers who sent it (:func:`user_of`): the user of
    the connection its command came over, as ``ServerApi.dispatch``
    stamped it (``user``).  The ``prompt`` event that echoes it names
    that user (:func:`name_prompts`), and so does the row of the task
    it starts, also when that is a message another user typed into a
    running task.  Where the server marks a sender's stamp with an
    epoch (``userEpoch``, see ``ServerApi._stamp_sender``) the prompt
    remembers that too (:func:`epoch_of`): it goes wherever the sender
    goes, and two prompts of one user with different epochs are not
    one sender's.

    A user and a program acting for that user can both queue a task.
    Keep the command's ``(automatic, cronJob)`` flags (:func:`origin_of`)
    with the message, so its task does not inherit the running one's.

    It also remembers the budget its sender set in the Task Info of its
    tab (:func:`budget_of`, the command's ``maxBudget``): what each
    task that a ``<task>`` message starts may spend, whatever else
    names a budget.

    Only the command handlers and those queues hold one: what goes on
    to an agent or into an event is the plain text (``str(prompt)``),
    which every serializer takes.
    """

    __slots__ = ("continued_task_id", "epoch", "max_budget", "origin", "prompt_ids", "user")
    prompt_ids: tuple[str, ...]
    continued_task_id: str
    user: str
    epoch: str
    max_budget: float | None
    origin: tuple[bool, bool]

    def __new__(
        cls,
        text: str = "",
        prompt_ids: tuple[str, ...] = (),
        continued_task_id: str = "",
        user: str = "",
        epoch: str = "",
        max_budget: float | None = None,
        origin: tuple[bool, bool] = (False, False),
    ) -> Self:
        """Return *text* as a prompt *user* sent under *prompt_ids* to continue a task."""
        prompt = super().__new__(cls, text)
        prompt.prompt_ids = prompt_ids
        prompt.continued_task_id = continued_task_id
        prompt.user = user
        prompt.epoch = epoch
        prompt.max_budget = max_budget
        prompt.origin = origin
        return prompt


class OwedEcho(IdentifiedPrompt):
    """A message whose recorded echo is owed, with the files it was sent with.

    A message typed into a task that has no row yet waits on
    ``AgentState.unattributed_prompt_echoes`` for the task that takes
    it (``commands._admit_steer``).  The echo recorded then
    (:meth:`JsonPrinter.drain_pending_user_messages`) and the one the
    run's announcement sends (``commands._announce_run_locked``) show
    the message's files as the echo sent on admission did
    (:meth:`JsonPrinter.sent_file_previews`), from the wire entries
    kept here.
    """

    __slots__ = ("files",)
    files: list[dict[str, Any]]

    def __new__(cls, prompt: str = "", files: list[dict[str, Any]] | None = None) -> Self:
        """Return *prompt*, with its ids and sender, as sent with the wire entries *files*."""
        echo = super().__new__(
            cls, prompt, tuple(prompt_ids_of(prompt)), continued_task_of(prompt), user_of(prompt),
            epoch_of(prompt), budget_of(prompt), origin_of(prompt),
        )
        echo.files = files or []
        return echo


def owed_files(echo: object) -> list[dict[str, Any]]:
    """Return the wire entries of the files *echo* was sent with ([] for any other prompt)."""
    return echo.files if isinstance(echo, OwedEcho) else []


def prompt_ids_of(prompt: object) -> list[str]:
    """Return the ids *prompt* was sent under ([] for a prompt sent without one)."""
    return list(prompt.prompt_ids) if isinstance(prompt, IdentifiedPrompt) else []


def continued_task_of(prompt: object) -> str:
    """Return the task *prompt* was sent to continue ("" for a prompt that names none)."""
    return prompt.continued_task_id if isinstance(prompt, IdentifiedPrompt) else ""


def user_of(prompt: object) -> str:
    """Return the user who sent *prompt* ("" when that is not known)."""
    return prompt.user if isinstance(prompt, IdentifiedPrompt) else ""


def epoch_of(prompt: object) -> str:
    """Return the epoch that the sender of *prompt* was stamped with ("" when with none)."""
    return prompt.epoch if isinstance(prompt, IdentifiedPrompt) else ""


def budget_of(prompt: object) -> float | None:
    """Return the budget (USD) the sender of *prompt* set for its tab (``None`` for none)."""
    return prompt.max_budget if isinstance(prompt, IdentifiedPrompt) else None


def origin_of(prompt: object) -> tuple[bool, bool]:
    """Return the ``(automatic, cronJob)`` flags of *prompt*, both false for typed messages."""
    return prompt.origin if isinstance(prompt, IdentifiedPrompt) else (False, False)


def sent_by[T](prompt: T, user: str, epoch: str = "") -> T | IdentifiedPrompt:
    """Return *prompt* as one that remembers its sender *user*, stamped with *epoch*.

    A text keeps the ids it was sent under, the task it continues,
    its budget and its origin.  A prompt that is no text, and any prompt
    while *user* is empty, comes back as it is.
    """
    if not (user and isinstance(prompt, str)):
        return prompt
    return IdentifiedPrompt(
        prompt, tuple(prompt_ids_of(prompt)), continued_task_of(prompt), user, epoch,
        budget_of(prompt), origin_of(prompt),
    )


def sent_as[T](prompt: T, other: object) -> T | IdentifiedPrompt:
    """Return *prompt* with the sender, epoch, budget and origin of *other*.

    A prompt that is no text, and any prompt when *other* has no
    sender, budget or origin to pass on, comes back as it is.
    """
    if not (isinstance(prompt, str) and isinstance(other, IdentifiedPrompt)) or not (
        other.user or other.max_budget is not None or any(other.origin)
    ):
        return prompt
    return IdentifiedPrompt(
        prompt, tuple(prompt_ids_of(prompt)), continued_task_of(prompt),
        other.user, other.epoch, other.max_budget, other.origin,
    )


def name_prompts(event: dict[str, Any], prompt: object) -> dict[str, Any]:
    """Return *event*, naming in ``promptIds`` the ids *prompt* was sent under.

    The field is left out for a prompt sent without an id, so a client
    that sends none gets the events it always got.  A ``prompt`` event,
    the echo of the prompt itself, also names who sent it (``user``,
    :func:`user_of`) when that is known.
    """
    ids = prompt_ids_of(prompt)
    if ids:
        event["promptIds"] = ids
    user = user_of(prompt)
    if user and event.get("type") == "prompt":
        event["user"] = user
    return event


@singularity.takes_over("multiuser.access")
def kept_apart(first: str, second: str) -> bool:
    """Report whether the users *first* and *second* are kept apart: neither sees the other.

    Never on a machine of one user.  Where several sign in, the private
    module answers: two users who are not its owner are apart unless a
    group of the user chat has them both, while the machine keeps its
    users apart.

    Args:
        first: A lower-cased address.
        second: Another one.
    """
    return False


def _sender(event: object) -> str:
    """Return the user that the ``prompt`` event *event* names as its sender; ``""`` for none."""
    if isinstance(event, dict) and event.get("type") == "prompt":
        user = event.get("user")
        return user if isinstance(user, str) else ""
    return ""


def named_senders(event: dict[str, Any]) -> set[str]:
    """Return the users that *event* names as who sent a prompt (:func:`name_prompts`).

    Args:
        event: A ``prompt`` event, or a payload whose ``events`` are
            those of a transcript (a ``task_events``).
    """
    nested = event.get("events")
    events = [event, *nested] if isinstance(nested, list) else [event]
    return set(map(_sender, events)) - {""}


def _unnamed(event: Any, hidden: set[str]) -> Any:
    """Return *event* without its ``user`` when it is a prompt that one of *hidden* sent."""
    if _sender(event) not in hidden:
        return event
    return {key: value for key, value in event.items() if key != "user"}


def shown_to(reader: str, event: dict[str, Any]) -> dict[str, Any]:
    """Return *event* as the user *reader* is sent it: no prompt names a sender they do not see.

    A message typed into a running task is shown to every reader of
    the task and kept in its transcript with the address of who typed
    it.  A reader who is kept apart from that user (:func:`kept_apart`)
    is sent the message without the address, while the task runs and
    in every replay of it: who else writes into a task that is shared
    with them is not theirs to know.

    Args:
        reader: The user of the tab that the event is sent for
            (``TabRegistry.user_of``): ``""`` for the owner of the
            machine, who sees everybody; a guest's address, with
            ``peer`` before it for a guest of another daemon.
        event: What :func:`named_senders` takes.

    Returns:
        *event* itself when *reader* sees every sender it names;
        otherwise a copy, in which the prompts of the others (the event
        and those of its ``events``) have no ``user``.
    """
    reader = reader.rpartition(" ")[2]
    if not reader:
        return event
    hidden = {user for user in named_senders(event) if kept_apart(reader, user)}
    if not hidden:
        return event
    shown = dict(_unnamed(event, hidden))
    if isinstance(event.get("events"), list):
        shown["events"] = [_unnamed(ev, hidden) for ev in event["events"]]
    return shown


def owner_wrote(user: str, owner: access.Viewer) -> bool:
    """Report whether a message that *user* sent is the owner's of this machine.

    Judged as ``ServerApi.dispatch`` stamps a command (``isOwner``):
    nobody's and the owner's own address are the owner's, a guest's of
    this machine is not, and any other address (a user of another
    daemon, whose link forwards their commands) only on a machine that
    is signed in nowhere, which serves that daemon's owner.

    Args:
        user: The sender a message remembers (:func:`user_of`).
        owner: The owner's viewer (``access.viewer_of({})``).
    """
    return owner.owns(user) and (not user or not owner.user or user == owner.user)


def reaches_agent(message: object, runs_for: str, owner: access.Viewer) -> bool:
    """Report whether the agent of a task running for *runs_for* is given *message*.

    A running agent holds the keys and connectors of the user it runs
    for, and everybody the task is shared with reads what it does.  So
    it takes instructions from that user alone: a guest's task from
    that guest, the owner's from the owner.  What anybody else writes
    into the task (a user it is shared with in full) waits until the
    task has ended and then runs as a task of their own, in their own
    context (``TaskRunner._redispatch_leftover_prompts``).

    Args:
        message: A prompt or an answer, which remembers who sent it
            (:func:`sent_by`); one that names nobody is the owner's.
        runs_for: The guest the task runs for (:func:`run_user`), ``""``
            for the owner.
        owner: The owner's viewer (``access.viewer_of({})``).
    """
    sender = user_of(message)
    return sender == runs_for or (not runs_for and owner_wrote(sender, owner))


def heard_user(agent_user: str, owner: access.Viewer) -> str:
    """Return the guest that a task sent by *agent_user* runs for; ``""`` for the owner.

    The one user whose messages and answers the agent is given
    (:func:`reaches_agent`).

    Args:
        agent_user: Who sent the task (``ChatSorcarAgent.user``).
        owner: The owner's viewer (``access.viewer_of({})``).
    """
    return "" if owner_wrote(agent_user, owner) else agent_user


def _answerer_locked(question_id: object) -> str | None:
    """Under ``STATE_LOCK``: who alone can answer the pending question *question_id*.

    Returns:
        The guest the asking task runs for, ``""`` for the owner
        (:func:`heard_user`); ``None`` when no task of this daemon waits
        on that question.
    """
    for state in agent_state.agent_states.values():
        if question_id and state.pending_ask_id == question_id and state.agent is not None:
            return heard_user(state.agent.user, access.viewer_of({}))
    return None


def run_user() -> str:
    """Return the guest the calling thread's task runs for, ``""`` for the owner."""
    ctx = user_context.current()
    return ctx.user if ctx else ""


def _awaits_agent(state: agent_state.AgentState, runs_for: str, owner: access.Viewer) -> bool:
    """Under ``STATE_LOCK``: whether a prompt the agent of *state* is given is queued."""
    return any(reaches_agent(message, runs_for, owner) for message in state.pending_user_messages)


def _take_pending_messages(
    state: agent_state.AgentState, runs_for: str, owner: access.Viewer,
) -> tuple[list[str], list[Attachment], list[str], list[str]]:
    """Under ``STATE_LOCK``: pop *state*'s queued prompts, their files and its deferred echoes.

    Only what the agent is given is popped (:func:`reaches_agent`, for
    a task that runs for *runs_for*): the prompts of anybody else, their
    files and their echoes stay queued for the end of the task.

    The files of every popped message are flattened into one list:
    the live agent shows them as one user message after the texts,
    which it gets as plain text (see :class:`IdentifiedPrompt`).  The
    last list names the popped prompts (:func:`prompt_ids_of`): the
    messages that stop waiting here.

    A request to end the calling agent's step so that it reads a message
    now (``commands._cmd_force_steer_message``) is withdrawn: the step
    that reads the queue is not the one to end, and the request is made
    under this lock only while its message waits, so none follows.
    """
    step_interrupt.withdraw()
    messages, files = state.pending_user_messages, state.pending_user_attachments
    taken = [i for i, m in enumerate(messages) if reaches_agent(m, runs_for, owner)]
    queued = [str(messages[i]) for i in taken]
    read = [prompt_id for i in taken for prompt_id in prompt_ids_of(messages[i])]
    attachments = [att for i in taken if i < len(files) for att in files[i]]
    for i in reversed(taken):
        del messages[i]
        del files[i : i + 1]
    echoes = state.unattributed_prompt_echoes
    deferred = [echo for echo in echoes if reaches_agent(echo, runs_for, owner)]
    echoes[:] = [echo for echo in echoes if not reaches_agent(echo, runs_for, owner)]
    return queued, attachments, deferred, read


class _BashState:
    """Bash buffering state for streaming output.

    Buffers bash output fragments and flushes them periodically to
    avoid overwhelming the frontend with tiny events.
    """

    __slots__ = (
        "buffer",
        "timer",
        "last_flush",
        "streamed",
        "streamed_chars",
        "capped",
        "flush_lock",
    )

    def __init__(self) -> None:
        self.buffer: list[str] = []
        self.timer: threading.Timer | None = None
        self.last_flush: float = 0.0
        self.streamed: bool = False
        #: Characters of the current tool call's output already
        #: buffered or flushed; the stream is cut at
        #: :data:`MAX_SYSTEM_OUTPUT_CHARS` (reset by the next
        #: ``tool_call`` / ``tool_result``).
        self.streamed_chars: int = 0
        #: True once the cut happened: the rest of the call's output is
        #: dropped, and its tool result is shown instead of blanked.
        self.capped: bool = False
        self.flush_lock = threading.RLock()

    def cancel_timer(self) -> None:
        """Under ``_bash_lock``: cancel the pending flush timer, if any."""
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def take_fragment(self, fragment: str) -> str:
        """Return the part of *fragment* still within the stream cap.

        Buffers up to :data:`MAX_SYSTEM_OUTPUT_CHARS` characters per
        tool call; the first fragment that does not fit is cut there
        and suffixed with :data:`SYSTEM_OUTPUT_CAP_MARKER`, every
        later one yields ``""``.

        Args:
            fragment: The streamed output fragment.

        Returns:
            The text to buffer (possibly empty).
        """
        if self.capped:
            return ""
        room = MAX_SYSTEM_OUTPUT_CHARS - self.streamed_chars
        self.streamed_chars += len(fragment)
        if len(fragment) <= room:
            return fragment
        self.capped = True
        return fragment[:room] + SYSTEM_OUTPUT_CAP_MARKER


def _clear_bash_state(bs: _BashState) -> None:
    """Under ``_bash_lock`` and *bs*'s ``flush_lock``: drop its buffer and pending timer."""
    bs.buffer.clear()
    bs.streamed = False
    bs.cancel_timer()


def _take_bash_text(bs: _BashState) -> str:
    """Under ``_bash_lock`` and *bs*'s ``flush_lock``: pop its buffered text, cancelling the
    timer."""
    bs.cancel_timer()
    text = "".join(bs.buffer)
    bs.buffer.clear()
    bs.last_flush = time.monotonic()
    return text


def _nothing() -> None:
    """Body of a ``locked_call`` whose point is the lock hold itself (waiting a holder out)."""


def _the_owner(tab_id: str) -> str:
    """Whose tab *tab_id* is for a printer no tab registry was given to: the owner's."""
    return ""


def _no_marks(tab_id: str) -> dict[str, str]:
    """What the user of *tab_id* may do in it, for a printer no agent server was given to."""
    return {}


class _PrinterThreadLocal(threading.local):
    """Per-thread printer state whose ``stop_event`` is process-visible.

    ``stop_event`` is a property over :mod:`kiss.core.stop_signal`
    rather than plain thread-local storage, so the single assignment
    that binds a stop event to a task thread (``task_runner``,
    ``chat_sorcar_agent``'s fan-out workers, ``sorcar_agent``'s
    sub-agents) also publishes it to code *below* the agent.  Model
    adapters need it to abort a stream that has gone silent: without it
    a stop is only noticed when the agent next prints, which left task
    ``709ebce3`` unstoppable for 178 seconds
    (``reports/stop_button_delay_2026-08-05.html``).  Keeping one
    storage location — instead of publishing to two — means the flag
    the agent polls and the flag the model watches can never disagree.
    """

    #: Who answered the question the thread's agent asked, until the
    #: event of that answer is printed (``JsonPrinter.answer_given_by``).
    answered_by = ""

    #: The content and keywords of the step ``usage_info`` the thread is
    #: printing, until it is recorded (``JsonPrinter._refresh_step_usage``).
    step_usage: tuple[Any, dict[str, Any]] | None = None

    @property
    def stop_event(self) -> threading.Event | None:
        """The calling thread's stop event, or ``None`` when unbound."""
        return stop_signal.get_thread_stop_event()

    @stop_event.setter
    def stop_event(self, event: threading.Event | None) -> None:
        stop_signal.set_thread_stop_event(event)


class JsonPrinter(Printer):
    """Base printer for browser-based UIs (task-id keyed).

    The current block type (``_current_block_type``) is stored in
    thread-local storage so concurrent task threads can each route
    their streamed tokens to the correct (thinking vs text) panel
    without corrupting each other.  Recording and bash buffering are
    per-task (keyed by ``task_id``) so one task's ``stop_recording()``
    or ``cleanup_task()`` does not destroy another task's state.

    The set of frontend tabs that should receive a task's events is
    looked up from ``_subscribers[task_id]``.  A tab subscribes via
    :meth:`subscribe_tab` (e.g. when the user opens the task in a new
    browser tab) and unsubscribes via :meth:`cleanup_tab` (when the tab
    closes).
    """

    @property
    def _current_block_type(self) -> str:
        return getattr(self._thread_local, "_cbt", "")

    @_current_block_type.setter
    def _current_block_type(self, value: str) -> None:
        self._thread_local._cbt = value

    @property
    def _bash_state(self) -> _BashState:
        """Return the bash buffering state for the current task.

        Each task gets its own ``_BashState`` so concurrent tasks
        cannot corrupt each other's bash buffer, ``streamed`` flag,
        or flush timer.  The caller must hold
        ``_bash_lock`` when accessing this in multi-threaded code.
        """
        key = self._task_key()
        bs = self._bash_states.get(key)
        if bs is None:
            bs = _BashState()
            self._bash_states[key] = bs
        return bs

    def _task_may_hold_state(self, key: str) -> bool:
        """Return whether NEW per-task state may be created for *key*.

        Never for a task ``cleanup_task`` freed: nothing would pop the
        entry again.  The one guard of every per-task store a straggler
        can reach: the usage offsets, the model override, the tool-call
        start, the image budget and the ``_BashState``.

        The ``_closed_tasks`` tombstone set is bounded, so after
        :data:`_CLOSED_TASK_MEMORY` later task cleanups an old task's
        tombstone is evicted and "not in ``_closed_tasks``" no longer
        proves the task was never closed — a sufficiently delayed
        ``bash_stream`` fragment could then recreate the freed state
        and broadcast stale output (gpt-5.6-sol conc review,
        finding 5), and a delayed fold of a child's spend could leave
        offsets nothing frees.  Until the first eviction, tombstone
        absence IS proof, and creation stays unconditional (also the
        behaviour every pre-existing direct-printer test relies on).
        After it, creation additionally requires the task to be a
        POSITIVELY ACTIVE producer in the agent-state registry
        (``is_task_active``) — a check that cannot forget, no matter
        how much later the straggler arrives.  The task-less key
        ``""`` is never closed and always passes.  Thread liveness is
        deliberately NOT accepted as a substitute: normal task
        finalization clears ``is_task_active`` and then runs
        ``cleanup_task`` on the SAME runner thread, so an already
        cleaned-up task's state can still be registered with a live
        thread while the runner executes its post-task tail — a
        ``thread_alive()`` fallback let exactly that tail recreate the
        freed state and emit stale output once its tombstone was
        evicted (gpt-5.6-sol round-2 review, finding 2).  Every real
        producer (UI runs, sub-agents, standalone runs) is registered
        active by ``agent_task_allocated`` — UI runs additionally by
        the task runner — before its first write under its task id, so
        the active-only gate never drops live output.

        Called with ``_lock`` held, which is why it
        reads the registry dict directly instead of via
        ``agent_state.get`` — taking ``STATE_LOCK`` here would create
        a ``_lock`` → ``STATE_LOCK`` edge inverting the established
        ``STATE_LOCK`` → printer-lock order.  The lock-free point read
        is safe: it is a single dict lookup plus a plain attribute
        read, and both race directions converge
        (a task observed live here is unregistered only at/after its
        cleanup, whose tombstone mark this caller's ``_lock`` section
        already checked; a task observed dead can only stay dead).

        Args:
            key: The task key a write wants state for.

        Returns:
            ``True`` when creating per-task state for *key* is safe.
        """
        if key in self._closed_tasks:
            return False
        if not key or not self._closed_tasks_evicted:
            return True
        state = agent_state.agent_states.get(key)
        return state is not None and state.is_task_active

    def __init__(self) -> None:
        self._thread_local = _PrinterThreadLocal()
        # The daemon's working directory, kept current by
        # ``_CommandsMixin._apply_new_work_dir``; the web printer fills
        # a ``configData`` without one from it.
        self.work_dir = ""
        # The agent server's end of a tab's view of a sub-agent (tab id,
        # the sub-agent's task id, the model it was launched with): it
        # tells the tab that the sub-agent is over and forgets the tab,
        # unless the tab shows something else by then.  Called for each
        # tab a page can hold when the sub-agent ends
        # (``sorcar_agent._notify_subagent_done``).
        self.end_subagent_view: Callable[[str, str, str], None] | None = None
        # Whose tab a tab id is: a guest's address, ``""`` for the owner
        # of the machine.  The agent server sets it to its tab registry's
        # answer (``TabRegistry.user_of``); a printer with clients sends
        # what it sends for a tab to the browsers of that user only
        # (``WebPrinter``).
        self.tab_user: Callable[[str], str] = _the_owner
        # What the user of a tab may do in the chat it shows: the
        # ``access`` and ``sharedBy`` every ``status`` frame of the tab
        # carries (:meth:`_mark_status`).  The agent server sets it
        # (``AgentServer.tab_marks``).
        self.tab_marks: Callable[[str], dict[str, str]] = _no_marks
        # Every printer lock is an RLock taken through ``locked_call``:
        # the runner's Stop injects KeyboardInterrupt into task threads,
        # and a plain ``with lock:`` leaks the lock when it lands right
        # after ``__enter__`` (gh-74174).  The printer is shared by every
        # task of the daemon, so a leak would wedge printing for good.
        self._lock = threading.RLock()
        self._bash_lock = threading.RLock()
        self._bash_states: dict[str, _BashState] = {}
        self._tokens_offsets: dict[str, int] = {}
        self._budget_offsets: dict[str, float] = {}
        self._steps_offsets: dict[str, int] = {}
        # Per-task wall-clock time of the latest ``tool_call``
        # broadcast, so ``_emit_tool_result`` can tell images the tool
        # CREATED during this call apart from old images it merely
        # mentioned.  Consumed (popped) by the call's own result so a
        # later unpaired result falls back to the short recency window
        # instead of an arbitrarily old cutoff.  Guarded by
        # ``self._lock``.
        self._tool_call_started: dict[str, float] = {}
        # Per-task total of base64 image bytes already embedded, so an
        # image-heavy task stops embedding before its replayed event
        # list outgrows the replay frame budget (see
        # _MAX_TASK_IMAGE_B64_BYTES).  Guarded by ``self._lock``.
        self._image_b64_used: dict[str, int] = {}
        # Task ids whose state cleanup_task already freed, newest last
        # and capped at _CLOSED_TASK_MEMORY entries.  A late usage
        # offset write for one of them is dropped instead of leaking a
        # dict entry nothing would pop again.
        self._closed_tasks: dict[str, None] = {}
        # Flips (monotonically) the first time the cap above evicts a
        # tombstone.  From then on "key not in _closed_tasks" no longer
        # proves the task was never closed, so per-task state CREATION
        # additionally requires a positive agent-state
        # liveness check (see _task_may_hold_state) — the
        # bounded tombstone set stays bounded without the guarantee
        # ever expiring (gpt-5.6-sol conc review, finding 5).
        self._closed_tasks_evicted = False
        self._recordings: dict[str, list[dict[str, Any]]] = {}
        # Recordings ``stop_recording`` retired but ``cleanup_task`` has
        # not freed yet.  A server-owned run records its final events
        # and stops recording while its state is still registered and
        # counts as running, so a viewer that attaches meanwhile must
        # still find them for its replay (the events table lags
        # behind).  Only runs whose state is still registered are kept
        # (see stop_recording), and the task runner cleans each of
        # those up; bridge-created runs (sub-agents) are unregistered
        # before they stop recording and are never kept.
        self._retired_recordings: dict[str, list[dict[str, Any]]] = {}
        self._subscribers: dict[str, set[str]] = {}
        # Standalone recording printers have no viewer registry. Once
        # this printer has managed viewers, an explicit origin is not
        # permission to bypass their retirement (even with no viewers left).
        self._subscriptions_managed = False
        self._subscriber_expiry: dict[str, float] = {}
        # Subscribed tabs no surface shows: a tab closed in every web
        # app while its task ran, or the tab a sub-agent was dispatched
        # in, subscribed for the headless client (a ``daemon_client``
        # run) that addressed it (see ``cleanup_tab``).  Their copies
        # go to local clients and to the streams that addressed the tab,
        # never to a page (``WebPrinter._fanout_stamped``), and they are
        # not viewers (``viewer_tab_ids``).
        self._headless_tabs: set[str] = set()
        # Tabs whose picker currently shows a running agent's model
        # instead of their user's pick, and the model each running task
        # switched itself to (see broadcast_agent_model_pick).
        self._model_override_tabs: set[str] = set()
        self._task_model_override: dict[str, str] = {}
        # Serialises {override-state update + modelPick broadcast} in
        # subscribe_tab's catch-up, broadcast_agent_model_pick, and
        # restore_model_pick.  Without it a restore could interleave
        # between a catch-up's state write (under ``_lock``) and its
        # broadcast (after ``_lock``), leaving the tab's picker showing
        # a dead agent's model while the tab is no longer in
        # ``_model_override_tabs`` — an inversion no later restore can
        # repair.  Held ACROSS the broadcast, which is safe: modelPick
        # events carry a ``tabId`` so ``broadcast`` never re-enters the
        # model-pick methods or this lock (base printer: early return;
        # WebPrinter: worktree tracking + socket send; MemoryPrinter:
        # list append), and no caller of the three methods holds any
        # printer lock.  Order: ``_model_pick_lock`` → ``_lock``.
        self._model_pick_lock = threading.RLock()
        # Makes "record a task event + choose its live recipients +
        # schedule their sends" atomic with respect to "snapshot a
        # running task's recording + schedule the replay that carries
        # it".  The page REPLACES a tab's transcript on a replay, so
        # with the two interleaved an event could render twice (in the
        # snapshot and again live, after the replay) or vanish (sent
        # live, then wiped by a replay whose snapshot predates it).
        # Under this lock every event is either in the snapshot (and
        # any live copy precedes the replay in the endpoint's FIFO
        # send queue, so the replay supersedes it) or recorded after it
        # (and its live copy follows the replay).  Persistence of a
        # task event is queued under it too, so the events table keeps
        # the live order.  Holders do O(1) work per event (plus one
        # shallow recording copy for a replay, whose payload is built
        # after release; see :meth:`replay_snapshot`): they only record,
        # queue and schedule sends, never block on I/O or the event
        # loop, and never take ``STATE_LOCK`` or an agent's lock.
        # Re-entrant: the setup-failure path broadcasts while holding
        # it.  Order: ``STATE_LOCK`` → ``_model_pick_lock`` →
        # ``delivery_lock`` → ``_lock``.
        self.delivery_lock = threading.RLock()
        # Replay send slot reserved by :meth:`replay_snapshot` on this
        # thread; the next ``task_events`` broadcast fills it.
        self._replay_slot = threading.local()

    @staticmethod
    def _coerce_task_id(value: Any) -> str:
        """Return *value* normalised to the printer's task-id string key.

        Accepts ``str`` and ``int`` (``task_history.id``).  Returns
        ``""`` for ``None``/empty input so callers can treat
        "no task" and "task id unset" uniformly.
        """
        if value is None or value == "":
            return ""
        return str(value)

    def _task_key(self) -> str:
        """Return the thread-local task key for per-task state lookups.

        Used for per-task usage offsets, recordings, and bash state.
        Falls back to ``""`` for threads without a ``task_id`` set
        (e.g. unit tests or pre-task lifecycle code paths).
        """
        return self._coerce_task_id(
            getattr(self._thread_local, "task_id", None),
        )

    def thread_binding(self) -> str:
        """Return the calling thread's task id, the key every event is routed by.

        Returns:
            The thread-local task key (``""`` when the thread runs no task).
        """
        return self._task_key()

    def adopt_thread_binding(self, binding: Any) -> None:
        """Route the calling thread's events to the task *binding* names.

        Args:
            binding: A task id from :meth:`thread_binding`.
        """
        self._thread_local.task_id = self._coerce_task_id(binding)

    def subscribe_tab(
        self, task_id: Any, tab_id: str, headless: bool = False,
    ) -> list[dict[str, Any]] | None:
        """Subscribe *tab_id* to receive every event broadcast for *task_id*.

        Used by the server when the user opens a chat tab that is
        backed by a running task: the tab subscribes to the task's
        event stream so live events flow to that tab.  Idempotent.

        Args:
            task_id: The task identifier (``task_history.id`` int or
                its string form).
            tab_id: The frontend tab id to subscribe.
            headless: The subscription serves the local clients and
                streams that addressed the tab, no page of this daemon
                shows it (see :meth:`cleanup_tab`); the default makes
                the tab a viewer (again).

        Returns:
            The task's recording list (live, or retired and not yet
            cleaned up) as of the subscription, or ``None`` when the
            task has none.  Taken in the same lock hold as the
            subscription, so every event the tab missed is in it.
            Recordings are append-only and ``stop_recording`` /
            ``cleanup_task`` only drop the printer's reference, so a
            replay passing this list to :meth:`replay_snapshot` sees
            every event recorded up to its snapshot, however the run
            ends meanwhile.
        """
        key = self._coerce_task_id(task_id)
        if not key or not tab_id:
            return None
        # _model_pick_lock keeps the catch-up's state write and its
        # broadcast atomic w.r.t. restore_model_pick: a restore racing
        # this subscribe used to discard the tab's membership and
        # broadcast the user's model FIRST, then the resumed catch-up
        # broadcast repainted the dead agent's model with the tab no
        # longer in _model_override_tabs — a stale label no later
        # restore could fix (restore early-returns for non-members).
        return locked_call(
            self._model_pick_lock, self._subscribe_tab_locked, key, tab_id, headless,
        )

    def _subscribe_tab_locked(
        self, key: str, tab_id: str, headless: bool,
    ) -> list[dict[str, Any]] | None:
        """``subscribe_tab`` under ``_model_pick_lock``: subscribe, then catch up the model
        label."""
        recording, catch_up = locked_call(
            self._lock, self._add_subscriber, key, tab_id, headless,
        )
        # Not for a tab kept for a run it does not show: its label is
        # that of the chat it shows.
        if catch_up and not (headless and self._unshown(tab_id, key)):
            self.broadcast_model_pick(catch_up, "agent", tab_id)
        return recording

    def _unshown(self, tab_id: str, key: str) -> bool:
        """Return whether *tab_id* is kept subscribed to the task *key* while it shows another chat.

        Never on a printer that keeps no such tab; see :meth:`WebPrinter.keep_unshown`.

        Args:
            tab_id: The frontend tab id.
            key: The task's key.
        """
        return False

    def _add_subscriber(
        self, key: str, tab_id: str, headless: bool,
    ) -> tuple[list[dict[str, Any]] | None, str]:
        """Under ``_lock``: add *tab_id* to *key*'s viewers (headless when *headless*).

        Returns the task's recording and the model the task's agent
        picked, if any: a tab joining a task whose agent already
        switched models missed that one-shot event, and would
        otherwise sit on the wrong label until the task ended.
        """
        self._sweep_expired_subscribers()
        self._subscriptions_managed = True
        viewers = self._subscribers.get(key)
        if viewers is None:
            viewers = set()
            self._subscribers[key] = viewers
        viewers.add(tab_id)
        if headless:
            self._headless_tabs.add(tab_id)
        else:
            # A surface (re)opening the tab makes it a viewer again.
            self._headless_tabs.discard(tab_id)
        catch_up = self._task_model_override.get(key, "")
        if catch_up:
            self._model_override_tabs.add(tab_id)
        return self._recording_ref(key), catch_up

    def agent_task_allocated(
        self,
        agent: Any,
        task_id: Any,
        chat_id: str = "",
    ) -> None:
        """Register (or re-key) *agent*'s run under its allocated task id.

        Duck-typed bridge called by ``ChatSorcarAgent.run`` the moment
        the run's ``task_history`` row id exists.  When the server
        pre-registered a state for this agent (a UI-launched run), the
        state is re-keyed to the persisted id; otherwise (parallel
        sub-agents, standalone runs) a fresh state is created from the
        calling thread's context.

        Args:
            agent: The live agent instance.
            task_id: The freshly allocated ``task_history`` row id.
            chat_id: The chat id the run belongs to.
        """
        key = self._coerce_task_id(task_id)
        if not key:
            return
        locked_call(agent_state.STATE_LOCK, _register_agent_task, agent, key, chat_id)

    def agent_task_finished(self, agent: Any, task_id: Any) -> None:
        """Mark *agent*'s run as finished and drop non-server states.

        Duck-typed bridge called from ``ChatSorcarAgent.run``'s
        ``finally``.  Server-owned states (UI-launched runs) are left
        entirely to the server's own task lifecycle — the task runner
        still does persistence / worktree post-processing
        after ``run()`` returns, so flipping ``is_task_active`` here
        would open a window where a concurrent merge/discard races the
        runner.  States the bridge created itself (sub-agents such as
        the ``/update`` and merge-conflict runs, standalone runs) are
        deactivated and removed here, and their per-task printer state
        is freed with :meth:`cleanup_task`, as no task runner frees it.

        The task's buffered Bash output is flushed first, while the
        state is still registered: a run stopped (or failed) between an
        accepted ``bash_stream`` fragment and its timer flush has no
        ``result`` print to flush it, and for a bridge-owned run no
        task runner flushes it later either — ``cleanup_task`` would
        drop the accepted text, and a flush after the unregister could
        no longer file it under the task.  A server-owned run's buffer
        is flushed here too; the runner's own flush before its terminal
        ``result`` then finds it empty.

        The state is dropped whatever Stop lands on the way.  A Stop's
        watchdog injects ``KeyboardInterrupt`` into the run's thread
        under ``STATE_LOCK`` for as long as the state names that thread
        (``task_runner.inject_if_owned``).  Were the lock waited for in
        slices (``locked_call``), an injection made during the wait
        would be raised in it: the state would stay registered, an
        active task of a thread that has left the run, and the
        watchdog's next injection would land in whatever a pooled
        thread (the merge-conflict resolver's) runs next.  The lock is
        therefore taken by one blocking ``acquire``, the first call of
        the ``finally`` block: no check point precedes it and none lies
        inside it, so it returns with the lock held, and what was
        injected meanwhile is raised there, after which nothing more
        can be injected.  The state is dropped under that hold, and the
        Stop goes on once the per-task state is freed.

        Args:
            agent: The live agent instance.
            task_id: The task id the run was registered under.
        """
        lock = agent_state.STATE_LOCK
        try:
            # Not under ``STATE_LOCK``: the flush's broadcast takes it.
            self.flush_bash_output(task_id)
        finally:
            try:
                # Blocking, and the block's first call: see above.
                lock.acquire()
            finally:
                try:
                    key = self._coerce_task_id(task_id)
                    dropped = locked_call(lock, _unregister_bridge_state, agent, key)
                finally:
                    try:
                        lock.release()
                    except RuntimeError:
                        # Ctrl-C on the main thread ended the wait itself:
                        # ``locked_call`` took the lock for the drop.
                        pass
                if dropped:
                    # Not under ``STATE_LOCK``: ``cleanup_task`` waits out an
                    # in-flight bash flush, whose broadcast takes that lock.
                    self.cleanup_task(key)

    def charge_task_usage(
        self, task_agent: Any, task_id: str, budget: float, tokens: int, steps: int,
        epoch: Any = None, key: str | None = None,
    ) -> None:
        """Charge a dispatched sub-task's spend to the task that dispatched it.

        Duck-typed bridge called from
        :func:`~kiss.agents.sorcar.agent_dispatch._attribute_dispatch_usage`
        when the calling task has a persisted row; the policy is
        :func:`~kiss.server.task_update.charge_side_channel_usage`
        (live-ledger bank plus a ``usage_info`` while the row is
        unfinished, row and ancestor updates once it is), which needs
        this server's agent registry for a running ancestor.

        Args:
            task_agent: The live agent of *task_id*.
            task_id: The calling task's persisted row id.
            budget: Cost in USD to charge.
            tokens: Tokens to charge.
            steps: Steps to charge.
            epoch: The ledger epoch the spend belongs to, or ``None``
                for the agent's current one.
            key: The key of a charge the caller may make again (it
                counts once), or ``None``.
        """
        from kiss.server.task_update import charge_side_channel_usage

        charge_side_channel_usage(
            self, task_agent, task_id, budget, tokens, steps, epoch=epoch, key=key,
        )

    def drain_pending_user_messages(self) -> tuple[list[str], list[Attachment]]:
        """Return and clear the current task's queued follow-up prompts and their files.

        Duck-typed bridge called by the agent's pre-step hook.  Also
        emits a durable ``recordOnly`` prompt echo for every message
        whose live echo could not be attributed to a task id at
        queueing time, so the echo lands in the correct trajectory,
        and a ``steer_settled`` event naming the messages read: the
        chat page takes the Delete and Force buttons off them.

        The agent is given the messages of the user its task runs for
        (:func:`reaches_agent`); anybody else's stay queued and run as
        tasks of their senders once this one ended.

        Returns:
            The queued user messages, oldest first, and the files
            attached to them.  Both empty when the calling thread has
            no task or nothing is queued.
        """
        state = agent_state.get(self._task_key())
        if state is None:
            return [], []
        queued, attachments, deferred, read = locked_call(
            agent_state.STATE_LOCK, _take_pending_messages, state, run_user(), access.viewer_of({}),
        )
        for msg in deferred:
            try:
                # ``read``: the agent took it as a message, which tells an
                # ``/ask`` that waited here from a side query, also when
                # it has no id for the ``steer_settled`` to name.
                echo = name_prompts(
                    {"type": "prompt", "text": str(msg), "steer": True, "read": True,
                     "recordOnly": True},
                    msg,
                )
                # The files the message was sent with, as its live echo
                # showed them.
                echo.update(self.sent_file_previews(owed_files(msg), self._task_key(), echo))
                self.broadcast(echo)
            except Exception:
                # Requeue so the durable echo is retried on the next
                # drain instead of being lost forever.
                logger.debug(
                    "recordOnly prompt echo broadcast failed",
                    exc_info=True,
                )
                locked_call(
                    agent_state.STATE_LOCK, state.unattributed_prompt_echoes.append, msg,
                )
        if read:
            try:
                self.broadcast({"type": "steer_settled", "steer": True, "promptIds": read})
            except Exception:
                # The messages are on their way to the model whatever
                # happens here: raising would lose them.  Their buttons
                # then stay until the task ends, and do nothing.
                logger.debug("steer_settled broadcast failed", exc_info=True)
        return queued, attachments

    def has_pending_user_messages(self) -> bool:
        """True when the current task has undrained follow-up prompts.

        Duck-typed bridge consulted by the agent's ``finish`` guard so
        a follow-up the user typed mid-step is injected before the
        task is allowed to end.  A prompt the agent is never given
        (:func:`reaches_agent`) does not keep the task from ending: it
        runs afterwards.
        """
        state = agent_state.get(self._task_key())
        if state is None:
            return False
        return locked_call(
            agent_state.STATE_LOCK, _awaits_agent, state, run_user(), access.viewer_of({}),
        )

    def live_worktree_branches(self) -> set[str]:
        """Return the ``kiss/wt-*`` branches owned by live agents.

        Duck-typed bridge used by ``SorcarAgent`` so its
        orphaned-worktree reclaim pass never adopts a branch another
        live agent is still using.
        """
        branches: set[str] = set()
        for state in agent_state.snapshot():
            # Every worktree of the agent: one per repository it isolates.
            worktrees = getattr(state.agent, "worktrees", None) if state.agent else None
            for wt in worktrees or []:
                branches.add(wt.branch)
        return branches

    def _fanout_targets(self, task_id: Any) -> list[str]:
        """Return a snapshot of subscriber tab ids for *task_id*.

        The tabs sent by name what the task's watchers are: a model
        pick, an ``askUserDone``, the run's end.  Not a tab kept
        subscribed to the task while it shows another chat
        (:meth:`_unshown`): that chat is what the tab shows on the
        machine of the stream that addressed it, and those would
        change its model label, end its answer mode or its run.

        Args:
            task_id: The task identifier from the event's ``taskId``.

        Returns:
            List of subscriber tab ids that should receive a copy of
            the event.  Empty when *task_id* is falsy or has no
            subscribers.
        """
        key = self._coerce_task_id(task_id)
        if not key:
            return []
        viewers = locked_call(self._lock, self._live_viewers, key)
        return [t for t in viewers if not self._unshown(t, key)]

    def _live_viewers(self, key: str) -> list[str]:
        """Under ``_lock``: the unexpired subscriber tab ids of *key*."""
        self._sweep_expired_subscribers()
        return list(self._subscribers.get(key) or ())

    def _fanout_plan(self, task_id: Any) -> tuple[list[str], set[str]]:
        """Return *task_id*'s fan-out targets and which of them are headless.

        One lock hold for both, on the per-event delivery path.

        Args:
            task_id: The task identifier from the event's ``taskId``.

        Returns:
            ``(targets, headless)``: the subscriber tab ids, and the
            subset no surface shows (see :meth:`cleanup_tab`), whose
            copies go to the local peers that addressed them only.
            A tab kept subscribed to the task while it shows another
            chat (:meth:`_unshown`) is of that subset whatever its
            other subscriptions have made of the tab since.
        """
        key = self._coerce_task_id(task_id)
        if not key:
            return [], set()
        targets, headless = locked_call(self._lock, self._fanout_plan_locked, key)
        headless.update(t for t in targets if t not in headless and self._unshown(t, key))
        return targets, headless

    def _fanout_plan_locked(self, key: str) -> tuple[list[str], set[str]]:
        """``_fanout_plan`` under ``_lock``."""
        targets = self._live_viewers(key)
        return targets, {t for t in targets if t in self._headless_tabs}

    def viewer_tab_ids(self, task_id: Any) -> list[str]:
        """Return the tab ids showing *task_id* on some surface.

        The fan-out targets of :meth:`_fanout_targets` minus the
        headless ones: the tabs a web app has open for the task, which
        is what a sub-agent spawn parents its tab under
        (``SorcarAgent._subagent_parent_tab_id``).

        Args:
            task_id: The task identifier.

        Returns:
            The viewer tab ids; empty when no surface shows the task.
        """
        targets, headless = self._fanout_plan(task_id)
        return [t for t in targets if t not in headless]

    def tasks_for_tab(self, tab_id: str) -> list[str]:
        """Return the task keys *tab_id* is currently subscribed to.

        The inverse of :meth:`_fanout_targets`.  A tab is normally
        subscribed to the one task it launched or is viewing, but a
        finished task's subscriber set lingers for a while (see
        :meth:`cleanup_task`), so right after a new run starts the list
        can name both the old and the new task; callers pick the live
        one via the agent-state registry.

        Args:
            tab_id: The frontend tab id.

        Returns:
            The subscribed task keys (``task_history`` ids as strings),
            empty when *tab_id* is subscribed to nothing.
        """
        return locked_call(self._lock, self._subscribed_keys, tab_id)

    def _subscribed_keys(self, tab_id: str) -> list[str]:
        """Under ``_lock``: the task keys whose unexpired viewers include *tab_id*."""
        self._sweep_expired_subscribers()
        return [key for key, viewers in self._subscribers.items() if tab_id in viewers]

    def _transient_targets(
        self, task_id: Any, tab_id: str = "",
    ) -> tuple[str, list[str]]:
        """Resolve every tab id watching a task, for transient broadcasts.

        The task is identified by the calling thread's task id when
        one is bound, else by the explicit *task_id* fallback — the
        latter covers calls made off the agent's run thread and calls
        near task teardown, when the thread-local key has already
        been cleared.  The watching tabs come from the subscriber
        registry, which :meth:`cleanup_task` keeps alive for a few
        minutes after the task ends precisely so post-task broadcasts
        still reach their tabs.

        All tabs are treated uniformly — the tab a task was launched
        from is subscribed like any viewer (see
        :meth:`subscribe_tab`), so no owner/viewer distinction
        exists. *tab_id* is a fallback only for unkeyed launch notices
        and printers that never managed subscriptions. Once viewers
        are managed, an explicit origin cannot bypass their retirement.

        Args:
            task_id: Explicit task id used when the calling thread
                has no thread-local ``task_id`` bound.
            tab_id: Extra tab id to include (deduplicated; ``""`` is
                ignored).

        Returns:
            ``(task_key, targets)``: the resolved task key (thread-
            local first, else the coerced *task_id* fallback — handed
            back so callers that also need the key, e.g.
            :meth:`broadcast_agent_model_pick`, never re-derive it and
            risk resolving a different key than the one the targets
            were computed for), and the sorted, deduplicated,
            non-empty tab ids — empty when no watching tab is
            resolvable at all.
        """
        task_key = self._task_key() or self._coerce_task_id(task_id)
        targets = {t for t in self._fanout_targets(task_key) if t}
        if tab_id and (not task_key or not self._subscriptions_managed):
            targets.add(tab_id)
        return task_key, sorted(targets)

    def broadcast_transient(
        self,
        event: dict[str, Any],
        task_id: Any = None,
        tab_id: str = "",
        current_tab: str = "",
    ) -> None:
        """Broadcast one ``tabId``-stamped copy of *event* per watching tab.

        The printer-side "transient, all-watching-tabs" primitive:
        the caller supplies a plain event (no ``tabId``) plus the ids
        identifying its task, and the printer resolves the watching
        tabs itself (see :meth:`_transient_targets`) and broadcasts
        one copy per tab.  The explicit per-copy ``tabId`` is what
        makes the event transient: ``broadcast`` implementations
        deliver such events only to clients (which filter by
        ``tabId``) and never record or persist them, so replaying a
        finished conversation cannot resurrect them.

        Unkeyed launch notices and standalone printers retain one
        fallback copy stamped with *tab_id* (possibly ``""``). A keyed
        event on a managed printer with no viewers sends no live copy.

        Resolving the watching tabs and broadcasting their copies form
        one step under :attr:`delivery_lock`, which :meth:`cleanup_tab`
        retires a subscription under: a tab unsubscribed meanwhile
        (bound to a machine, re-subscribed by a replay) is either no
        target or gets its copy before the retirement, never after it.

        Args:
            event: The event to broadcast; must not carry ``tabId``.
            task_id: Explicit task id used when the calling thread
                has no thread-local ``task_id`` bound (off-thread
                calls, task teardown).
            tab_id: Fallback tab for unkeyed launch notices and printers
                that have never managed subscriptions.
            current_tab: A tab its caller found still showing the task
                (the tab of a Merge, claimed by it): a target whether
                or not its subscription lapsed, or ``""``.
        """
        locked_call(
            self.delivery_lock, self._broadcast_transient_copies,
            event, task_id, tab_id, current_tab,
        )

    def _broadcast_transient_copies(
        self, event: dict[str, Any], task_id: Any, tab_id: str, current_tab: str,
    ) -> None:
        """Under ``delivery_lock``: the resolution and sends of :meth:`broadcast_transient`."""
        task_key, targets = self._transient_targets(task_id, tab_id)
        if current_tab and current_tab not in targets:
            targets = sorted([*targets, current_tab])
        if not targets and (not task_key or not self._subscriptions_managed):
            targets = [tab_id]
        for target in targets:
            self.broadcast({**event, "tabId": target})

    def broadcast_launch_phase(self, text: str, tab_id: str = "") -> None:
        """Show what the daemon is doing before the agent's first output.

        Between the prompt echo and the first model token a task spends
        seconds classifying, retiring the previous worktree and checking
        out a new one, with nothing on screen.  ``launch_phase`` is a
        transient event (see :meth:`broadcast_transient`) the chat
        page renders as a single status line at the end of the
        transcript, replaced by each later phase and removed by an
        empty *text* — or by the agent's first event, whichever comes
        first.

        Args:
            text: The phase label, e.g. ``"Classifying task…"``;
                ``""`` clears the line.
            tab_id: Extra tab id to include; see :meth:`broadcast_transient`.
        """
        self.broadcast_transient({"type": "launch_phase", "text": text}, tab_id=tab_id)

    def broadcast_model_pick(
        self,
        model: str,
        source: str,
        tab_id: str,
    ) -> None:
        """Show *model* in the model picker of *tab_id*.

        ``modelPick`` carries an explicit ``tabId`` so it is routed as a
        transient system event: delivered verbatim to every connected
        client (which filters on ``tabId``) and never recorded into the
        task's event log, so replaying a finished conversation cannot
        resurrect a stale picker label.

        Args:
            model: Model name to display.
            source: ``"agent"`` for the display-only model a running
                agent switched itself to, or ``"restore"`` for the
                user's own pick coming back when the task ends.
            tab_id: The tab whose picker to update.
        """
        if not model or not tab_id:
            return
        self.broadcast(
            {
                "type": "modelPick",
                "model": model,
                "source": source,
                "tabId": tab_id,
            },
        )

    def broadcast_agent_model_pick(
        self, model: str, tab_id: str, task_id: Any = None,
    ) -> None:
        """Show a running agent's *model* in every tab watching its task.

        The launching tab plus every viewer subscribed to the agent's
        task (history-resume tabs, chat viewers) get the override, so
        each window watching the agent sees what it is actually
        running.  Every other tab keeps showing its own user's pick.
        Target resolution is shared with :meth:`broadcast_transient`
        (see :meth:`_transient_targets`); this method additionally
        remembers each target so :meth:`restore_model_pick` can hand
        the picker back, which is why it does not simply delegate to
        the plain transient primitive.

        Each target is remembered so the picker can be handed back
        when the task ends — and only then, which is why a task whose
        agent never switched models costs nothing.

        Args:
            model: The model the agent just switched to.
            tab_id: The tab the agent's task was launched in (``""``
                when the agent runs outside a tab).
            task_id: Optional explicit task id used to look up the
                viewer tabs when the calling thread has no
                thread-local ``task_id`` bound (e.g. a call made off
                the agent's run thread).  Ignored when the
                thread-local key is available, which is the normal
                on-thread case.
        """
        if not model:
            return
        # _model_pick_lock: the target registration and the broadcasts
        # form one atomic step w.r.t. restore_model_pick, so a restore
        # that observes a target in _model_override_tabs always puts
        # its own broadcast AFTER the agent broadcast it overrides.
        locked_call(self._model_pick_lock, self._agent_model_pick_locked, model, tab_id, task_id)

    def _agent_model_pick_locked(self, model: str, tab_id: str, task_id: Any) -> None:
        """``broadcast_agent_model_pick`` under ``_model_pick_lock``."""
        # The task key is resolved ONCE, by _transient_targets
        # itself (D-R5): re-deriving it here duplicated the
        # resolution rule and could drift from the key the targets
        # were computed for.
        task_key, targets = self._transient_targets(task_id, tab_id)
        locked_call(self._lock, self._remember_agent_model_pick, task_key, targets, model)
        for target in targets:
            self.broadcast_model_pick(model, "agent", target)

    def _remember_agent_model_pick(
        self, task_key: str, targets: list[str], model: str,
    ) -> None:
        """Under ``_lock``: mark *targets* as overridden and store the task's model."""
        self._model_override_tabs.update(targets)
        # Never (re)store the override of a task cleanup_task
        # already closed: the entry would resurrect the
        # completed task's metadata and every LATER subscriber
        # would catch up to the dead agent's model, with no
        # cleanup left to pop it (gpt-5.6-sol conc review,
        # finding 4).  cleanup_task marks _closed_tasks and
        # pops the override under this same _model_pick_lock →
        # _lock pair, so the check cannot be interleaved.  The
        # transient broadcast still goes out to the lingering
        # subscribers — post-task broadcasts reaching their tabs
        # during the linger window is the subscriber set's
        # documented purpose (see _transient_targets).
        if task_key and self._task_may_hold_state(task_key):
            self._task_model_override[task_key] = model

    def restore_model_pick(self, model: str, tab_id: str) -> None:
        """Put *tab_id*'s own picker back to *model*, if an agent took it.

        A no-op for a tab that never showed an override, so an ordinary
        task ends without putting anything extra on the wire.

        Args:
            model: The model the user picked for this tab.
            tab_id: The tab whose picker to hand back.
        """
        # _model_pick_lock: membership check, discard, and broadcast
        # are atomic w.r.t. the two agent-pick writers, so the wire
        # order of modelPick events always matches the final
        # _model_override_tabs state (see the lock's __init__ comment).
        locked_call(self._model_pick_lock, self._restore_model_pick_locked, model, tab_id)

    def _restore_model_pick_locked(self, model: str, tab_id: str) -> None:
        """``restore_model_pick`` under ``_model_pick_lock``."""
        if locked_call(self._lock, self._forget_model_override, tab_id):
            self.broadcast_model_pick(model, "restore", tab_id)

    def _forget_model_override(self, tab_id: str) -> bool:
        """Under ``_lock``: drop *tab_id*'s override membership; False when it had none."""
        if tab_id not in self._model_override_tabs:
            return False
        self._model_override_tabs.discard(tab_id)
        return True

    def _inject_task_id(self, event: dict[str, Any]) -> dict[str, Any]:
        """Return *event* with ``taskId`` injected from thread-local storage.

        If *event* already has ``taskId`` set, it is returned unchanged.
        Otherwise the thread-local ``task_id`` (when set) is copied in.

        Args:
            event: The event dictionary.

        Returns:
            The (possibly augmented) event dictionary.
        """
        if event.get("taskId") is not None:
            return event
        key = self._task_key()
        if key:
            return {**event, "taskId": key}
        return event

    @staticmethod
    def _tab_stamped_task_record(
        event: dict[str, Any],
    ) -> tuple[dict[str, Any], str] | None:
        """Return the copy of a ``tabId``-stamped event kept under its task.

        Only the :data:`TAB_STAMPED_TASK_EVENT_TYPES` (all of them
        persisted display events) that also carry a ``taskId`` are
        kept; every other tabId-stamped event is a transient targeted
        broadcast.  Encodes the persisted JSON here so callers can do
        it before taking :attr:`delivery_lock`.

        Args:
            event: The tabId-stamped event (not mutated).

        Returns:
            ``(record, encoded)``: the tabId-stripped copy and its
            JSON, or ``None`` for a transient targeted broadcast.
        """
        if (
            event.get("type") not in TAB_STAMPED_TASK_EVENT_TYPES
            or not event.get("taskId")
        ):
            return None
        record = {k: v for k, v in event.items() if k != "tabId"}
        return record, json.dumps(record)

    def _keep_tab_stamped_task_event(
        self, record: dict[str, Any], encoded: str,
    ) -> None:
        """Record and persist a ``tabId``-stamped event under its own task.

        *record* and *encoded* come from :meth:`_tab_stamped_task_record`.
        The record is appended to that task's in-memory recording and
        queued for persistence under the event's OWN ``taskId`` — the
        emitters of these events (``commands._echo_injected_prompt``,
        ``task_runner._broadcast_failure_result``) always stamp the
        persisted ``task_history`` row id, so the event is filed by that
        id rather than through :meth:`_persist_event`, which resolves
        the task's LIVE agent (retired once the task finished).

        Args:
            record: The tabId-stripped event.
            encoded: Its JSON.
        """
        self._record_task_event(record)
        _queue_chat_event(encoded, task_id=str(record["taskId"]))

    def _persistence_task_id(self, event: dict[str, Any]) -> str:
        """Return the ``task_history`` id a display event is filed under.

        Looks up the agent state registered for ``event["taskId"]``
        (under ``STATE_LOCK``) and reads its agent's published
        ``last_task_id`` through the property, which takes the same
        lock the publishing assignment takes; it answers ``""`` for an
        agent that has not run yet, so an event is never filed under an
        empty id.  An ``ask_answer`` and the echo of a steering message
        (a ``prompt`` with ``steer``) are filed under their own stamp
        instead: ``commands._broadcast_ask_answer`` and
        ``commands._echo_injected_prompt`` stamp them with the OWNER
        task's persisted row id, and either may well land after that
        task finished and its agent was cleared — it must still
        survive a history reopen.  Must not be called under
        :attr:`delivery_lock`.

        Args:
            event: The event dictionary (must already have ``taskId``
                injected when applicable).

        Returns:
            The persisted task id, or ``""`` when the event is not
            persisted (not a display event, or no published id).
        """
        if event.get("type") not in _DISPLAY_EVENT_TYPES:
            return ""
        key = self._coerce_task_id(event.get("taskId"))
        if not key:
            return ""
        if event.get("type") == "ask_answer" or event.get("steer"):
            return key
        state = agent_state.get(key)
        agent = state.agent if state is not None else None
        task_id = getattr(agent, "last_task_id", "")
        return str(task_id) if task_id else ""

    def _persist_event(self, event: dict[str, Any]) -> None:
        """Queue a display event for persistence if applicable.

        Args:
            event: The event dictionary (must already have ``taskId``
                injected when applicable).
        """
        task_id = self._persistence_task_id(event)
        if task_id:
            _queue_chat_event(event, task_id=task_id)

    def _read_offset(
        self, offsets: dict[str, _OffsetT], default: _OffsetT,
    ) -> _OffsetT:
        """Read the current task's entry of a usage-offset dict.

        Args:
            offsets: The task-keyed offset dict to read.
            default: Value to report when the task has no entry.

        Returns:
            The current task's offset, or *default*.
        """
        get: Callable[[str, _OffsetT], _OffsetT] = offsets.get
        return locked_call(self._lock, get, self._task_key(), default)

    def _write_offset(
        self, offsets: dict[str, _OffsetT], value: _OffsetT,
    ) -> None:
        """Store the current task's entry of a usage-offset dict.

        Held under ``self._lock`` — the same lock ``cleanup_task``
        pops these dicts under — and silently dropped for a task that
        has already been cleaned up.  Writers are not limited to the
        task's own thread: ``_attribute_sub_usage`` folds a finished
        sub-agent's spend into its parent's offsets from the
        sub-agent's thread, so a write can land after the parent's
        cleanup.  Without the guard that write re-creates an entry
        nothing will ever pop again (R09-7).

        Args:
            offsets: The task-keyed offset dict to write.
            value: The new offset for the current task.
        """
        locked_call(self._lock, self._store_offset, offsets, self._task_key(), value)

    def _store_offset(
        self, offsets: dict[str, _OffsetT], key: str, value: _OffsetT,
    ) -> None:
        """Under ``_lock``: ``offsets[key] = value`` unless *key*'s task was cleaned up."""
        if self._task_may_hold_state(key):
            offsets[key] = value

    def set_usage_offsets(
        self, task_id: Any, budget: float, tokens: int, steps: int,
    ) -> None:
        """Store all three usage offsets of an explicitly named task.

        The ``budget_offset`` / ``tokens_offset`` / ``steps_offset``
        setters key on the CALLING thread's task, which is right for the
        task's own agent thread but not for a server or side-channel
        thread folding a child's spend into a parent it does not run:
        ``task_update`` runs the ``/update`` child on a worker thread, and
        its attribution to the parent landed under the worker's (empty)
        key, so the parent's tab under-counted until the parent's own
        thread rewrote its offset.  Naming the task writes it where the
        parent's ``usage_info`` reads.  Dropped for a cleaned-up task,
        like :meth:`_write_offset`.

        Args:
            task_id: The parent task whose offsets change.
            budget: The parent's banked USD total.
            tokens: The parent's banked token total.
            steps: The parent's banked step total.
        """
        key = self._coerce_task_id(task_id)
        locked_call(self._lock, self._store_usage_offsets, key, budget, tokens, steps)

    def _store_usage_offsets(
        self, key: str, budget: float, tokens: int, steps: int,
    ) -> None:
        """Under ``_lock``: store *key*'s three offsets unless its task was cleaned up."""
        if not self._task_may_hold_state(key):
            return
        self._budget_offsets[key] = budget
        self._tokens_offsets[key] = tokens
        self._steps_offsets[key] = steps

    def _usage_offsets(self) -> tuple[float, int, int]:
        """Read the current task's ``(budget, tokens, steps)`` offsets in ONE lock hold.

        ``set_usage_offsets`` writes all three under one hold from a
        side-channel thread; reading them one property at a time let a
        ``result`` carry the cost of one generation and the token and
        step totals of the next.
        """
        return locked_call(self._lock, self._usage_offsets_locked, self._task_key())

    def _usage_offsets_locked(self, key: str) -> tuple[float, int, int]:
        return (
            self._budget_offsets.get(key, 0.0),
            self._tokens_offsets.get(key, 0),
            self._steps_offsets.get(key, 0),
        )

    @property
    def tokens_offset(self) -> int:
        """Per-task token-count offset used when broadcasting ``usage_info``.

        Backed by a ``task_id``-keyed dict so concurrent tasks never
        clobber each other's accumulated tokens.
        """
        return self._read_offset(self._tokens_offsets, 0)

    @tokens_offset.setter
    def tokens_offset(self, value: int) -> None:
        self._write_offset(self._tokens_offsets, value)

    @property
    def budget_offset(self) -> float:
        """Per-task dollar-budget offset used when broadcasting ``usage_info``."""
        return self._read_offset(self._budget_offsets, 0.0)

    @budget_offset.setter
    def budget_offset(self, value: float) -> None:
        self._write_offset(self._budget_offsets, value)

    @property
    def steps_offset(self) -> int:
        """Per-task step-count offset used when broadcasting ``usage_info``."""
        return self._read_offset(self._steps_offsets, 0)

    @steps_offset.setter
    def steps_offset(self, value: int) -> None:
        self._write_offset(self._steps_offsets, value)

    def cleanup_tab(
        self, tab_id: str, keep_task_id: Any = None, headless: bool = False,
    ) -> None:
        """Remove *tab_id* from every subscriber and override set.

        Should be called when a frontend tab is closed.  The
        underlying per-task state (recording, bash buffer, offsets)
        is NOT touched here: those belong to the task, not the tab,
        and survive a tab close so a freshly-opened tab on the same
        task can still pick up the running stream.  Call
        :meth:`cleanup_task` to drop the per-task state when the task
        itself ends.

        This also runs when a tab merely re-subscribes (session
        replay, new chat), so it must stay safe to call on a live tab.
        A session replay that re-subscribes the tab to the running
        task passes that task as *keep_task_id*: the tab is shared by
        every window, so dropping and re-adding that subscription
        would fan a task event emitted in between out to no window.

        A tab closed on every surface while its task runs passes that
        task as *keep_task_id* with *headless* set when a headless
        client addressed the tab (a ``daemon_client`` run's own
        ``api-…`` tab): the run's copies are that client's only way to
        see its result, so the subscription stays, but the tab is no
        longer a viewer (:meth:`viewer_tab_ids`) and its copies reach
        no web app (:meth:`WebPrinter._fanout_stamped`).  A
        surface resuming the chat into the tab subscribes it again and
        clears the mark.

        Args:
            tab_id: The frontend tab identifier to drop.
            keep_task_id: A task whose subscription of *tab_id* is
                left in place (``None`` drops every subscription).
            headless: Mark the kept subscription as shown on no
                surface.  Ignored without a kept task.
        """
        if not tab_id:
            return
        keep_key = self._coerce_task_id(keep_task_id)
        # _model_pick_lock: this is a WRITER of the model-override
        # lifecycle state, so it must be serialized with the
        # subscribe/pick/restore trio.  Without it a
        # broadcast_agent_model_pick that had already snapshotted its
        # targets could resume after this cleanup and re-add the
        # cleaned tab to _model_override_tabs (and emit a trailing
        # agent modelPick to it) — resurrecting state no later restore
        # could fix (gpt-5.6-sol conc review, finding 4).
        # delivery_lock: a delivery whose targets were resolved before
        # this retirement (a fan-out, transient or talk copy for the
        # tab) is sent wholly before it, so nothing of a task the tab
        # stopped watching reaches it afterwards -- after a bind to a
        # machine, interleaved with the machine's chat.  Order:
        # _model_pick_lock → delivery_lock → _lock, the established edges.
        locked_call(
            self._model_pick_lock,
            locked_call, self.delivery_lock,
            locked_call, self._lock,
            self._unsubscribe_tab, tab_id, keep_key, headless and bool(keep_key),
        )

    def _unsubscribe_tab(self, tab_id: str, keep_key: str, headless: bool) -> None:
        """Under ``_model_pick_lock``, ``delivery_lock`` and ``_lock``: drop *tab_id* from every
        task but *keep_key*, marked headless when *headless*."""
        self._model_override_tabs.discard(tab_id)
        self._sweep_expired_subscribers()
        kept = False
        for task_key in list(self._subscribers.keys()):
            if task_key == keep_key:
                kept = tab_id in self._subscribers[task_key]
                continue
            viewers = self._subscribers[task_key]
            viewers.discard(tab_id)
            if not viewers:
                self._subscribers.pop(task_key, None)
                self._subscriber_expiry.pop(task_key, None)
        if headless and kept:
            self._headless_tabs.add(tab_id)
        else:
            self._headless_tabs.discard(tab_id)

    def cleanup_task(
        self,
        task_id: Any,
        subscriber_linger_seconds: float = 300.0,
    ) -> None:
        """Remove all per-task state for *task_id* to free memory.

        Called by the task-runner once a task has fully terminated, and
        by :meth:`agent_task_finished` for a run the bridge registered
        itself.  Cancels any pending bash flush timer and drops the per-task
        recording, persist-agent, and usage-offset entries.

        Bash-state teardown synchronizes with in-flight flushes in two
        steps: the popped state's buffer is cleared (under
        ``_bash_lock``), so a flush that has not yet captured the text
        finds nothing to send; then the state's ``flush_lock`` is
        acquired and released (after ``_bash_lock`` is dropped, so the
        lock order matches :meth:`_flush_bash`), so a flush that
        already captured and is broadcasting finishes BEFORE this
        method returns.  After ``cleanup_task`` returns, no stale
        ``system_output`` for the task can be broadcast.  The
        ``_closed_tasks`` mark (under ``_lock``) lands BEFORE the bash
        pop, so a straggler ``print(type="bash_stream")`` — whose
        guard checks the mark and creates state atomically under
        ``_lock`` — can never re-create the entry under the dead key.

        The subscriber set is preserved for ``subscriber_linger_seconds``
        so a broadcast that lands just after the task ends still fans
        out to the originating tab.
        Expired sets are pruned opportunistically (no timer thread per
        task) by every subscriber-map operation — previously they were
        kept for the tab's whole lifetime, leaking one entry per
        completed task in long-lived tabs.  A tab that closes earlier
        is still removed immediately via :meth:`cleanup_tab`.

        Args:
            task_id: The task identifier whose state should be freed.
            subscriber_linger_seconds: How long the task's subscriber
                set survives to serve post-task broadcasts; ``<= 0``
                prunes synchronously.
        """
        key = self._coerce_task_id(task_id)
        if not key:
            return
        # The ``_closed_tasks`` mark (under ``_lock``, below) is taken
        # BEFORE the bash state is popped (under ``_bash_lock``): the
        # ``bash_stream`` branch of :meth:`print` checks the mark and
        # creates its state atomically under ``_lock``, so with this
        # order every state a straggler fragment could create either
        # sees the mark (and is dropped) or still exists when the pop
        # below runs — no interleaving can resurrect an entry keyed by
        # a dead task id.
        #
        # _model_pick_lock: this pops ``_task_model_override`` — model-
        # override lifecycle state — so it must be serialized with the
        # subscribe/pick/restore trio.  Without it a
        # broadcast_agent_model_pick paused between its target snapshot
        # and its state write could resume after this cleanup and
        # recreate the completed task's override, feeding a dead
        # agent's model to every later subscriber (gpt-5.6-sol conc
        # review, finding 4).  Order: _model_pick_lock → _lock.
        locked_call(
            self._model_pick_lock, locked_call, self._lock,
            self._free_task_state, key, subscriber_linger_seconds,
        )
        bs = locked_call(self._bash_lock, self._pop_bash_state, key)
        if bs is not None:
            # Wait out a flush that captured its text before the clear
            # and is still broadcasting under ``flush_lock`` — its
            # output belongs to the task's lifetime and must land
            # before cleanup completes.
            locked_call(bs.flush_lock, _nothing)

    def _free_task_state(self, key: str, subscriber_linger_seconds: float) -> None:
        """Under ``_model_pick_lock`` and ``_lock``: drop *key*'s per-task state."""
        self._recordings.pop(key, None)
        self._retired_recordings.pop(key, None)
        self._task_model_override.pop(key, None)
        self._tokens_offsets.pop(key, None)
        self._budget_offsets.pop(key, None)
        self._steps_offsets.pop(key, None)
        self._tool_call_started.pop(key, None)
        self._image_b64_used.pop(key, None)
        self._closed_tasks.pop(key, None)
        self._closed_tasks[key] = None
        while len(self._closed_tasks) > _CLOSED_TASK_MEMORY:
            self._closed_tasks.pop(next(iter(self._closed_tasks)))
            self._closed_tasks_evicted = True
        if key in self._subscribers:
            # A linger of zero or less is already past its deadline: the
            # sweep below drops the set at once.
            self._subscriber_expiry[key] = time.monotonic() + subscriber_linger_seconds
        self._sweep_expired_subscribers()

    def _prune_headless_tabs(self) -> None:
        """Under ``_lock``: forget headless marks of tabs subscribed to nothing any more."""
        if self._headless_tabs:
            subscribed: set[str] = set()
            for viewers in self._subscribers.values():
                subscribed |= viewers
            self._headless_tabs &= subscribed

    def _pop_bash_state(self, key: str) -> _BashState | None:
        """Under ``_bash_lock``: remove *key*'s bash state, cancelling its flush timer."""
        bs = self._bash_states.pop(key, None)
        if bs is not None:
            _clear_bash_state(bs)
        return bs

    def _sweep_expired_subscribers(self) -> None:
        """Drop subscriber sets whose post-task linger has expired.

        Must be called with ``self._lock`` held.  Cheap when nothing
        is pending (the expiry map only holds completed tasks still
        inside their linger window), so every subscriber-map operation
        can afford to call it — this replaces a per-task timer thread.
        """
        if not self._subscriber_expiry:
            return
        now = time.monotonic()
        expired = False
        for key, deadline in list(self._subscriber_expiry.items()):
            if now >= deadline:
                del self._subscriber_expiry[key]
                self._subscribers.pop(key, None)
                expired = True
        if expired:
            self._prune_headless_tabs()

    def _buffer_bash_fragment(self, text: str) -> tuple[_BashState | None, bool]:
        """Under ``_lock``: append a bash_stream fragment to the task's buffer.

        Returns the task's bash state and whether the caller must flush
        now; ``(None, False)`` when the fragment is dropped.

        No-resurrection guard, closing the one straggler path the
        sibling guards (_flush_bash, _emit_tool_result,
        _format_tool_call, _collect_result_images, _write_offset) left
        open: a bash fragment arriving after ``cleanup_task`` must not
        re-create the freed ``_BashState`` — the creating
        ``_bash_state`` property would insert an entry keyed by a dead
        task id that nothing ever pops (a permanent leak), and its
        immediate flush (``last_flush`` 0.0) would broadcast post-task
        ``system_output`` to the lingering subscriber set.  The check
        and the create are ATOMIC w.r.t. ``cleanup_task``, which marks
        ``_closed_tasks`` under ``_lock`` BEFORE popping the state
        under ``_bash_lock``: either the mark precedes this block
        (fragment dropped) or the state created here still exists when
        the pop runs.  Lock order ``_lock`` → ``_bash_lock`` is acyclic
        — no path acquires ``_lock`` while holding ``_bash_lock``
        (broadcasts run under ``flush_lock`` only).  The task-less
        ""-key path is unaffected: cleanup_task never closes "".
        """
        key = self._task_key()
        if key in self._closed_tasks:
            return None, False
        return locked_call(self._bash_lock, self._append_bash_fragment, key, text)

    def _append_bash_fragment(self, key: str, text: str) -> tuple[_BashState | None, bool]:
        """Under ``_lock`` and ``_bash_lock``: the buffering step of ``_buffer_bash_fragment``."""
        if key not in self._bash_states and not self._task_may_hold_state(key):
            return None, False
        bs = self._bash_state
        fragment = bs.take_fragment(text)
        if fragment:
            bs.buffer.append(fragment)
        flush_now = bool(fragment) and time.monotonic() - bs.last_flush >= 0.1
        if fragment and not flush_now and bs.timer is None:
            bs.timer = threading.Timer(0.1, partial(self.flush_bash_output, key))
            bs.timer.daemon = True
            # On the task's thread, for each burst of a command's output: a
            # Stop raised as the start takes the lock of the thread's event
            # would leave the timer never run and no later one started.
            call_without_injection(bs.timer.start)
        return bs, flush_now

    def _end_bash_stream(self, key: str) -> bool:
        """Under ``_bash_lock``: reset *key*'s stream flags for the next tool call.

        Returns whether the ending call's output was streamed in full:
        a stream cut at the cap is not a substitute for the result (the
        bounded result is the only copy of the tail).  A non-creating
        lookup: a tool event arriving after ``cleanup_task`` must not
        resurrect the freed state.
        """
        live = self._bash_states.get(key)
        if live is None:
            return False
        streamed = live.streamed and not live.capped
        live.streamed = False
        live.capped = False
        live.streamed_chars = 0
        return streamed

    def _mark_tool_call_started(self, key: str) -> None:
        """Under ``_lock``: stamp the start time of *key*'s current tool call.

        Same guard as ``_write_offset``: a straggler tool_call for a
        cleaned-up task must not re-create an entry nothing pops.
        Taskless calls (key "") are not recorded at all — no
        ``cleanup_task`` ever pops "".
        """
        if key and self._task_may_hold_state(key):
            self._tool_call_started[key] = time.time()

    def _reserve_image_budget(self, key: str, size: int) -> bool:
        """Under ``_lock``: charge *size* embedded-image bytes to *key*; False when over budget.

        Same guards as ``_write_offset`` / ``_tool_call_started``: no
        empty key (nothing pops ""), no resurrection after
        ``cleanup_task``.
        """
        used = self._image_b64_used.get(key, 0)
        if used + size > _MAX_TASK_IMAGE_B64_BYTES:
            return False
        if key and self._task_may_hold_state(key):
            self._image_b64_used[key] = used + size
        return True

    def _flush_bash(self) -> None:
        """Flush the current task's bash buffer (see :meth:`flush_bash_output`)."""
        self.flush_bash_output(self._task_key())

    def flush_bash_output(self, task_id: Any) -> None:
        """Broadcast the buffered bash output of *task_id* now, attributed to it.

        Keyed explicitly, not by the calling thread's task binding:
        the task runner's own terminal ``result`` of a stopped or
        failed run goes out after ``ChatSorcarAgent.run`` restored
        the worker thread's previous binding, and the trailing
        ``system_output`` of the task's last command must still land
        BEFORE that ``result``.

        Capturing the buffered text and broadcasting it is ONE critical
        section under the state's per-task ``flush_lock`` (the text
        copy itself additionally under ``_bash_lock``).  Two
        consequences: a concurrent ``cleanup_task`` — it clears the
        buffer under ``_bash_lock`` and then takes ``flush_lock`` —
        either waits for an in-flight broadcast or leaves nothing to
        capture, so stale text from a previous turn is never sent; and
        the agent thread's own flush
        before a ``tool_result`` / ``tool_call`` / ``result`` waits for
        a timer flush that is mid-broadcast, so the trailing
        ``system_output`` of a command can never land AFTER the event
        that ends it.  W2-F5: the ``broadcast()`` is NOT under the
        printer-global ``_bash_lock``, so a slow transport send (socket
        writes in ``WebPrinter``) does not block other tasks'
        ``print(type="bash_stream")``.

        Uses a NON-creating state lookup: a straggler flush (e.g. a
        timer callback that fired before ``cleanup_task`` could cancel
        it) must not resurrect the just-freed ``_BashState`` — the
        ``_bash_state`` property would re-insert it into
        ``_bash_states`` keyed by a dead task id, leaking it forever
        and allowing a stale ``system_output`` broadcast attributed to
        the finished task.  A missing state has nothing to flush.

        Args:
            task_id: The task identifier (``task_history.id`` int or
                its string form) whose buffer is flushed; ``""`` or
                ``None`` when the caller has no task, a no-op.
        """
        key = self._coerce_task_id(task_id)
        bs = locked_call(self._bash_lock, self._bash_states.get, key)
        if bs is None:
            return
        locked_call(bs.flush_lock, self._flush_bash_state, bs, key)

    def _flush_bash_state(self, bs: _BashState, key: str) -> None:
        """Under *bs*'s ``flush_lock``: take its buffered text and broadcast it under *key*."""
        text = locked_call(self._bash_lock, _take_bash_text, bs)
        if not text:
            return
        event: dict[str, Any] = {"type": "system_output", "text": text}
        if key:
            event["taskId"] = key
        self.broadcast(event)

    def start_recording(self) -> None:
        """Start recording broadcast events for the current task.

        No-op when no thread-local ``task_id`` is set.
        """
        key = self._task_key()
        if not key:
            return
        locked_call(self._lock, operator.setitem, self._recordings, key, [])

    def ensure_recording_for_task(self, task_id: Any) -> None:
        """Make sure an event recording exists for *task_id*.

        Unlike :meth:`start_recording` this is keyed explicitly (no
        thread-local binding needed) and never clears an existing
        recording.  Used by the task runner for a run that fails in
        SETUP — before ``ChatSorcarAgent.run`` ever started the run's
        recording — so its terminal ``result`` can be recorded under
        the run's (possibly provisional) task id and replayed to a
        viewer that attached inside the end-of-run race window
        (audit0903 F4).

        Args:
            task_id: The task identifier (``task_history.id`` int, its
                string form, or a provisional client/registry id).
        """
        key = self._coerce_task_id(task_id)
        if not key:
            return
        locked_call(self._lock, self._recordings.setdefault, key, [])

    @staticmethod
    def _filter_and_coalesce(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter to display events and merge consecutive deltas.

        Args:
            raw: Unfiltered list of recorded events.

        Returns:
            Display-relevant events with consecutive deltas merged.
        """
        filtered = [e for e in raw if e.get("type") in _DISPLAY_EVENT_TYPES]
        return _coalesce_events(filtered)

    def stop_recording(self) -> list[dict[str, Any]]:
        """Stop recording for the current task and return its display events.

        While the task's agent state is still registered (a server-owned
        run: the task runner still counts it as running and frees it
        with :meth:`cleanup_task`), the recording stays readable by
        :meth:`subscribe_tab`, :meth:`peek_recording_for_task` and
        :meth:`replay_snapshot`, so a viewer attaching now replays the
        run's final events.  A run whose state is already gone (the
        printer bridge unregisters sub-agent and standalone runs, and
        frees their per-task state, just before they stop recording)
        can no longer be attached to, so its recording is dropped.
        ``STATE_LOCK`` makes the check and the retirement atomic with
        respect to a viewer's attach.

        Returns:
            List of display-relevant events with consecutive deltas
            merged.  Empty when no recording is active.
        """
        key = self._task_key()
        if not key:
            return []
        raw = locked_call(
            agent_state.STATE_LOCK, locked_call, self._lock, self._retire_recording, key,
        )
        return self._filter_and_coalesce(raw)

    def _retire_recording(self, key: str) -> list[dict[str, Any]]:
        """Under ``STATE_LOCK`` and ``_lock``: pop *key*'s live recording.

        A recording whose state is still registered is kept as retired
        for late viewers; see ``_retired_recordings``.
        """
        raw = self._recordings.pop(key, None)
        if raw is None:
            return []
        if key in agent_state.agent_states:
            self._retired_recordings[key] = raw
        return raw

    def _recording_ref(self, task_id: Any) -> list[dict[str, Any]] | None:
        """Return *task_id*'s live or retired raw recording list itself.

        Must be called with ``self._lock`` held.

        Args:
            task_id: The task identifier.

        Returns:
            The recording list (not a copy), or ``None`` when the task
            has none.
        """
        key = self._coerce_task_id(task_id)
        rec = self._recordings.get(key)
        if rec is None:
            rec = self._retired_recordings.get(key)
        return rec

    def recording_of(self, task_id: Any) -> list[dict[str, Any]] | None:
        """Return *task_id*'s recording list, or ``None`` when the task has none.

        What :meth:`subscribe_tab` returns, for a replay that reads the
        run it is to show before it subscribes its tab: the list is
        append-only, so the snapshot the replay takes of it later
        (:meth:`replay_snapshot`) holds every event recorded until then.

        Args:
            task_id: The task identifier.
        """
        return locked_call(self._lock, self._recording_ref, task_id)

    def peek_recording_for_task(self, task_id: Any) -> list[dict[str, Any]]:
        """Return a snapshot of *task_id*'s in-memory recording.

        Keyed explicitly instead of by the calling thread's task
        binding. Used by the server when a
        tab opens a STILL-RUNNING task (e.g. a freshly spawned
        ``run_parallel`` sub-agent): the task's events reach the
        database through an asynchronous writer, so a replay loaded
        from the events table can miss the transcript head — the live
        recording is the authoritative copy while the task runs.

        Args:
            task_id: The task identifier (``task_history.id`` int or
                its string form).

        Returns:
            List of display-relevant events with consecutive deltas
            merged.  Empty when the task has no recording (a recording
            retired by ``stop_recording`` still counts until
            ``cleanup_task``).
        """
        return self._filter_and_coalesce(locked_call(self._lock, self._snapshot_recording, task_id))

    def _snapshot_recording(
        self, task_id: Any, recording: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Under ``_lock``: a copy of *recording*, or of *task_id*'s recording when ``None``."""
        if recording is None:
            recording = self._recording_ref(task_id)
        return list(recording or ())

    @contextmanager
    def replay_snapshot(
        self,
        task_id: Any,
        conn_id: str = "",
        recording: list[dict[str, Any]] | None = None,
        tab_id: str = "",
    ) -> Iterator[list[dict[str, Any]]]:
        """Snapshot a running task's recording and reserve its replay slot.

        Under :attr:`delivery_lock` this copies *recording* — the list
        :meth:`subscribe_tab` returned when the viewer subscribed, so a
        run that stops recording or is cleaned up meanwhile cannot take
        it away — or, when the task had none then, the task's current
        recording, and reserves the replay's place in its
        recipients' FIFO send queues (see :meth:`_reserve_replay_send`).
        Every task event is thus either in the snapshot or delivered
        after the replay.  The lock is released before the block runs,
        so filtering, coalescing and serializing a long transcript
        stall no other delivery.  The snapshot is filtered to display
        events but not coalesced: the block builds the replay payload
        with ``server._coalesced_replay_events``, the single
        coalescing site for a replay of persisted or live events.
        The block's next ``task_events``
        :meth:`broadcast` on this thread fills the reserved slot.  The
        slot is created before any send is scheduled and cancelled on
        exit, whatever interrupts the reservation or the block (task
        threads receive an asynchronous ``KeyboardInterrupt`` on
        stop), so no send waits for it forever.

        Args:
            task_id: The running task (``""`` when none is running).
            conn_id: The requesting connection for a connection-scoped
                replay, ``""`` for one sent to every client.
            recording: The recording list the viewer's
                :meth:`subscribe_tab` returned, or ``None``.
            tab_id: The tab the replay is stamped with; an unscoped
                replay reaches only the local peers that can show it.

        Yields:
            The snapshot's display events, in recording order.
        """
        slot: Future[str] = Future()
        try:
            raw = locked_call(
                self.delivery_lock, self._replay_snapshot_locked, task_id, conn_id, recording,
                slot, tab_id,
            )
            self._replay_slot.future = slot
            yield [e for e in raw if e.get("type") in _DISPLAY_EVENT_TYPES]
        finally:
            self._replay_slot.future = None
            slot.cancel()

    def _replay_snapshot_locked(
        self, task_id: Any, conn_id: str, recording: list[dict[str, Any]] | None,
        slot: Future[str], tab_id: str,
    ) -> list[dict[str, Any]]:
        """Under ``delivery_lock``: snapshot the recording and reserve the replay's send slot."""
        raw = locked_call(self._lock, self._snapshot_recording, task_id, recording)
        self._reserve_replay_send(slot, conn_id, tab_id)
        return raw

    def _reserve_replay_send(self, slot: Future[str], conn_id: str, tab_id: str) -> None:
        """Schedule replay sends whose payload *slot* supplies later.

        The base printer has no transport and schedules nothing.

        Args:
            slot: The future the serialised replay is set on.
            conn_id: Connection the replay is scoped to, or ``""``.
            tab_id: The tab the replay is stamped with.
        """

    def _take_replay_slot(self, event: dict[str, Any]) -> Future[str] | None:
        """Pop this thread's reserved replay slot for a replay *event*.

        Args:
            event: The event being broadcast.

        Returns:
            The reserved slot when *event* is a ``task_events`` replay
            and :meth:`replay_snapshot` reserved one, else ``None``.
        """
        slot: Future[str] | None = getattr(self._replay_slot, "future", None)
        if slot is None or event.get("type") != "task_events":
            return None
        self._replay_slot.future = None
        return slot

    def _record_task_event(self, event: dict[str, Any]) -> bool:
        """Record a task-id-injected event under its task.

        The recording step every ``broadcast`` implementation performs
        for an event filed under a task: the event joins the task's
        in-memory recording.

        Args:
            event: A broadcast event, already task-id-injected.

        Returns:
            Whether *event* was changed on the way (a step's usage
            brought up to date, :meth:`_refresh_step_usage`): a caller
            that encoded it before encodes it again.
        """
        return locked_call(self._lock, self._record_event, event)

    @staticmethod
    def _step_usage_event(
        content: Any, kwargs: dict[str, Any], offsets: tuple[float, int, int],
    ) -> dict[str, Any]:
        """Return a step's ``usage_info``: its session's counters plus the task's *offsets*."""
        budget_offset, tokens_offset, steps_offset = offsets
        total_cost, exact_cost = cost_fields(
            kwargs.get("cost", "N/A"), kwargs.get("cost_usd"), budget_offset,
        )
        event: dict[str, Any] = {
            "type": "usage_info",
            "text": str(content),
            "total_tokens": kwargs.get("total_tokens", 0) + tokens_offset,
            "cost": total_cost,
            "total_steps": kwargs.get("total_steps", 0) + steps_offset,
            # The offsets added above, exactly as published (the task's
            # banked totals, one coherent triple): the orphan recovery of
            # the task's row reads from them which remote charges the
            # event's totals hold (``_charges_held_by_usage_event``).
            "banked": [budget_offset, tokens_offset, steps_offset],
        }
        if exact_cost is not None:
            event["cost_usd"] = exact_cost
        # Per-step provenance for the cost report: the model that
        # served the step (a ``set_model`` switch is otherwise
        # invisible in task_history) and its prompt-cache read
        # tokens (0 = the static prefix missed the cache).
        for key in ("cache_read", "model"):
            if key in kwargs:
                event[key] = kwargs[key]
        return event

    def _refresh_step_usage(self, event: dict[str, Any], key: str) -> bool:
        """Under ``_lock``: bring the step's ``usage_info`` being recorded up to *key*'s offsets.

        The step read the offsets when it built the event, and records
        it here, later: a side channel that banked a charge in between
        has published the task's new totals already
        (``task_update._publish_charge``), and the step's event, recorded
        after that one with the offsets from before it, ended the
        transcript with less than the task had spent.  The offsets are
        written under ``_lock``, held here, so the event is recorded
        with the ones in force now, as their stamp says.  No lock of the
        publishers is held meanwhile: a step must not wait for a bank.

        Returns:
            Whether *event* was changed.
        """
        step = self._thread_local.step_usage
        if step is None or event.get("type") != "usage_info":
            return False
        offsets = self._usage_offsets_locked(key)
        if event.get("banked") == list(offsets):
            return False
        event.update(self._step_usage_event(*step, offsets))
        return True

    def _record_event(self, event: dict[str, Any]) -> bool:
        """Append *event* to the live or retired recording for its task.

        Looks up the recording list by the event's ``taskId``, which
        :meth:`_inject_task_id` has already filled in from the thread
        binding when the emitter left it unset; an explicit ``""``
        (``tasks_updated``, ``new_tab``) means "no task" and is not
        recorded.  A recording ``stop_recording`` retired while the task's state is still
        registered keeps receiving events: the task runner broadcasts
        the terminal ``result`` of a run that failed before its first
        step after the agent stopped recording, and a viewer attaching
        after that broadcast (a relayed sub-agent tab's
        ``resumeSession``) replays the retired recording, which must
        hold it.  Must be called with ``self._lock`` held.

        Returns:
            Whether *event* was changed (:meth:`_refresh_step_usage`).
        """
        key = self._coerce_task_id(event.get("taskId"))
        if not key:
            return False
        refreshed = self._refresh_step_usage(event, key)
        rec = self._recording_ref(key)
        if rec is not None:
            rec.append(event)
        return refreshed

    def connected_users(self) -> list[str]:
        """Return the users to send their own ``tabs_state`` to, the owner (``""``) first.

        A printer without clients knows the owner only.
        """
        return [""]

    def connected_viewers(self) -> dict[str, access.Viewer]:
        """Return who each of :meth:`connected_users` is to the access rules.

        An event that carries what only some may see (a project, the
        project of a chat, the tags of a task) is made once per
        connected user, for the viewer that user is, and sent with
        :meth:`broadcast_to_user`.  A printer without clients answers
        with the owner alone.

        Returns:
            The viewer of each connected user, under the name
            :meth:`broadcast_to_user` takes (``""`` for the owner),
            the owner first.
        """
        return {user: access.viewer_of({}, user) for user in self.connected_users()}

    def broadcast_to_user(self, user: str, event: dict[str, Any]) -> None:
        """Send *event*, which names no tab, to the clients of *user* only.

        Args:
            user: One of :meth:`connected_users`: a guest's address, or
                ``""`` for the owner of the machine.  A printer without
                clients has the owner alone, whose event it treats as
                any other.
            event: The event dictionary (a ``tabs_state``).
        """
        self.broadcast(event)

    def _mark_status(self, event: dict[str, Any]) -> None:
        """Say on a ``status`` frame of a tab what the tab's user may do in its chat.

        ``access`` and ``sharedBy`` (:attr:`tab_marks`), which the page
        reads to open or close the composer of a chat that is shared
        with its user.  A frame that carries them already keeps them.

        An ``askUser`` says whose the question is, likewise: ``answerer``,
        the one user whose answer the asking agent takes
        (:func:`_answerer_locked`).  A page offers its answer box to
        that user alone.

        Args:
            event: The event about to be sent; marked in place.
        """
        kind = event.get("type")
        tab_id = event.get("tabId")
        if kind == "status" and tab_id and "access" not in event:
            event.update(self.tab_marks(tab_id))
        elif kind == "askUser" and "answerer" not in event:
            answerer = locked_call(
                agent_state.STATE_LOCK, _answerer_locked, event.get("questionId"),
            )
            if answerer is not None:
                event["answerer"] = answerer

    def broadcast(self, event: dict[str, Any]) -> None:
        """Inject the thread-local taskId, record, and persist the event.

        Subclasses that own a transport (WebSocket connections, etc.) add
        their own emission logic AFTER calling the recording /
        persistence path — see :class:`WebPrinter` in
        ``web_server.py``.  The default implementation here is
        sufficient for tests that only need the recording and
        persistence side effects.

        A ``recordOnly`` marker (a durable copy of a prompt echo that
        was already rendered live at queueing time — see
        ``SorcarAgent._drain_pending_user_messages``) is stripped
        before recording; this default implementation has no transport,
        so record + persist is exactly the marker's semantics.

        Args:
            event: The event dictionary to broadcast.
        """
        stamp_event_ts(event)
        self._mark_status(event)
        event.pop("recordOnly", None)
        if "tabId" in event:
            kept = self._tab_stamped_task_record(event)
            if kept is not None:
                self._keep_tab_stamped_task_event(*kept)
            return
        event = self._inject_task_id(event)
        task_id = self._persistence_task_id(event)
        # One step, as in ``WebPrinter``: a task's events are stored in
        # the order they are recorded in (a step's usage and the totals
        # a side channel published are told apart by it).
        with self.delivery_lock:
            self._record_task_event(event)
            if task_id:
                _queue_chat_event(event, task_id=task_id)

    def _broadcast_result(
        self,
        text: str,
        total_tokens: int = 0,
        cost: str = "N/A",
        step_count: int = 0,
        cost_usd: float | None = None,
    ) -> None:
        budget_offset, tokens_offset, steps_offset = self._usage_offsets()
        cost, exact = cost_fields(cost, cost_usd, budget_offset)
        total_tokens = total_tokens + tokens_offset
        step_count = step_count + steps_offset
        event: dict[str, Any] = {
            "type": "result",
            "text": text or "(no result)",
            "total_tokens": total_tokens,
            "cost": cost,
            "step_count": step_count,
        }
        if exact is not None:
            event["cost_usd"] = exact
        parsed = parse_result_yaml(text) if text else None
        if parsed:
            event["success"] = parsed.get("success")
            event["is_continue"] = bool(parsed.get("is_continue", False))
            event["summary"] = str(parsed["summary"])
        self.broadcast(event)

    def _check_stop(self) -> None:
        ev = self._thread_local.stop_event
        if ev is not None and ev.is_set():
            raise KeyboardInterrupt("Agent stop requested")

    def print(self, content: Any, type: str = "text", **kwargs: Any) -> None:
        """Render content by broadcasting events to connected clients.

        Args:
            content: The content to display.
            type: Content type (e.g. "text", "prompt", "tool_call",
                "tool_result", "result").
            **kwargs: Additional options such as tool_input, is_error, cost,
                total_tokens.
        """
        # An ``llm_call`` is the billing record of a call already paid
        # for; a Stop must not drop it (the stopped call's own record is
        # printed while the Stop is in flight).
        if type != "llm_call":
            self._check_stop()
        if type == "text":
            from io import StringIO

            from rich.console import Console

            buf = StringIO()
            Console(file=buf, highlight=False, width=120, no_color=True).print(content)
            text = buf.getvalue()
            if text.strip():
                self.broadcast({"type": "text_delta", "text": text})
            return
        if type in ("system_prompt", "prompt"):
            shown = {"type": type, "text": str(content)}
            # A task's own prompt names the user the task runs for, as
            # the echo of a message typed into it names its sender.
            state = agent_state.get(self._task_key()) if type == "prompt" else None
            user = getattr(state.agent, "user", "") if state is not None else ""
            if user:
                shown["user"] = user
            self.broadcast(shown)
            return
        if type == "bash_stream":
            bs, flush_now = locked_call(self._lock, self._buffer_bash_fragment, str(content))
            if bs is None:
                return
            if flush_now:
                # Outside ``_lock``: _flush_bash broadcasts under the
                # state's ``flush_lock``, and broadcast() takes
                # ``_lock`` — holding ``_lock`` here would close a
                # ``_lock`` → ``flush_lock`` → ``_lock`` cycle.
                self._flush_bash()
            # Use the state captured above — the creating
            # ``_bash_state`` property would resurrect a state
            # that ``cleanup_task`` freed while ``broadcast`` was
            # running, leaking it forever under a dead task id.
            locked_call(self._bash_lock, setattr, bs, "streamed", True)
            return
        if type == "tool_call":
            self._flush_bash()
            locked_call(self._bash_lock, self._end_bash_stream, self._task_key())
            self.broadcast({"type": "text_end"})
            self._format_tool_call(
                str(content),
                kwargs.get("tool_input", {}),
                call_id=kwargs.get("call_id"),
            )
            return
        if type == "tool_result":
            self._emit_tool_result(
                content,
                tool_name=kwargs.get("tool_name", ""),
                is_error=kwargs.get("is_error", False),
                tool_input=kwargs.get("tool_input"),
                interrupted=bool(kwargs.get("interrupted", False)),
            )
            return
        if type == "usage_info":
            # Kept until the event is recorded: offsets published in
            # between are added to it there (``_refresh_step_usage``).
            self._thread_local.step_usage = (content, kwargs)
            try:
                self.broadcast(self._step_usage_event(content, kwargs, self._usage_offsets()))
            finally:
                self._thread_local.step_usage = None
            return
        if type == "llm_call":
            # The part of ``cost`` that is a Whisper fee (audio transcribed
            # for the request, ``KISSAgent._transcription_fees``), recorded
            # only when there is one: ``cost`` minus it is what the tokens
            # cost, which is what a recomputation from the tokens gives.
            try:
                fee = float(kwargs.get("transcription_cost") or 0.0)
            except (TypeError, ValueError):
                fee = 0.0
            # The part of ``cache_write`` written for the provider's long
            # lifetime (``KISSAgent._usage_of_response``), which has a price
            # of its own; recorded only when there is one.
            long_lived = int(kwargs.get("cache_write_long", 0) or 0)
            # The upstream provider OpenRouter served the call from
            # (``openrouter_provider``), recorded when the response named
            # one: each provider has a prompt cache of its own.
            provider = str(kwargs.get("provider") or "")
            # A keep-alive ping (``KISSAgent._execute_tool_keeping_cache_warm``)
            # says so: it sent its step's request again and generated nothing.
            ping = bool(kwargs.get("ping", False))
            self.broadcast(
                {
                    "type": "llm_call",
                    "model": str(kwargs.get("model") or ""),
                    "step": int(kwargs.get("step", 0) or 0),
                    "duration_ms": int(kwargs.get("duration_ms", 0) or 0),
                    "input_tokens": int(kwargs.get("input_tokens", 0) or 0),
                    "output_tokens": int(kwargs.get("output_tokens", 0) or 0),
                    "cache_read": int(kwargs.get("cache_read", 0) or 0),
                    "cache_write": int(kwargs.get("cache_write", 0) or 0),
                    "cost": float(kwargs.get("cost", 0.0) or 0.0),
                    # A routine turn (see ``KISSAgent._turn_effort``), the
                    # effort it ran at ("" = the model's own) and whether
                    # ``routine_turn_effort`` chose that effort.
                    "routine": bool(kwargs.get("routine", False)),
                    "effort": str(kwargs.get("effort") or ""),
                    "lowered": bool(kwargs.get("lowered", False)),
                    # Why the provider ended the response (``end_turn``,
                    # ``max_tokens``, ``refusal``, ``content_filter``...): a
                    # session lost to a filter or an output cap is then
                    # visible in the event log instead of inferred.
                    "stop_reason": str(kwargs.get("stop_reason") or ""),
                    **({"transcription_cost": fee} if fee > 0 else {}),
                    **({"cache_write_long": long_lived} if long_lived > 0 else {}),
                    **({"provider": provider} if provider else {}),
                    **({"ping": True} if ping else {}),
                }
            )
            return
        if type in RECORD_EVENT_TYPES:
            # A record of something the framework did (a compaction, a
            # finish-gate stage): the keyword fields are the
            # event, persisted as given.
            self.broadcast({"type": type, **{k: _jsonable(v) for k, v in kwargs.items()}})
            return
        if type == "result":
            # A flush timer armed by the last ``bash_stream`` fragment
            # must not deliver its output below the final answer.
            self._flush_bash()
            self.broadcast({"type": "text_end"})
            self._broadcast_result(
                str(content),
                kwargs.get("total_tokens", 0),
                kwargs.get("cost", "N/A"),
                kwargs.get("step_count", 0),
                kwargs.get("cost_usd"),
            )

    def answer_given_by(self, user: str) -> None:
        """Remember who answered the question the calling thread's agent asked.

        The answer goes back to the agent as the result of its
        ``ask_user_question`` call, and the ``tool_result`` event of
        that call, which the calling thread prints next, then names
        *user* (``user``): the one who answered may not be the user the
        task runs for.

        Args:
            user: The user whose answer the agent is about to read
                (``""`` when that is not known).
        """
        self._thread_local.answered_by = user

    def _emit_tool_result(
        self,
        content: Any,
        *,
        tool_name: str,
        is_error: Any,
        tool_input: Any,
        interrupted: bool = False,
    ) -> None:
        """Broadcast a ``tool_result`` event with the shared treatment.

        The one emission path of ``print(type="tool_result")``: every
        ``tool_result`` event carries
        ``tool_name`` (downstream consumers key panel labels and
        highlighting on it), ``finish`` results are suppressed, and
        already-streamed bash output is deduplicated: the result of a
        call streamed whole keeps only the tool's own lines
        (:func:`~kiss.core.printer.bash_status_lines`), without which
        the transcript of a failed command reads as that of one that
        passed.

        Args:
            content: The tool's return value.
            tool_name: Name of the tool that produced the result.
            is_error: Whether the result represents an error.
            tool_input: The originating tool input dict when available
                (used to stamp ``path`` / ``start_line`` for Read
                results).
            interrupted: ``True`` when the user stopped the tool call
                through its panel's Stop button.  The event is flagged
                ``interrupted`` and keeps its content even for a Bash
                call whose output was streamed (normally cut to the
                tool's status as a duplicate), so the panel can show
                that the call was cut short rather than ending silently.
        """
        self._flush_bash()
        show_result = tool_name != "finish"
        streamed = locked_call(self._bash_lock, self._end_bash_stream, self._task_key())
        # Consume the pairing tool_call's start time: this result ends
        # the call, and a LATER result arriving without its own
        # tool_call must use the short fallback window rather than
        # this call's stale cutoff.
        started = locked_call(self._lock, self._tool_call_started.pop, self._task_key(), None)
        result_content = (
            "\n".join(bash_status_lines(str(content))) if streamed and not interrupted
            else truncate_result(str(content))
        )
        if show_result:
            event: dict[str, Any] = {
                "type": "tool_result",
                "content": result_content,
                "is_error": is_error,
                "tool_name": tool_name,
            }
            if interrupted:
                event["interrupted"] = True
            if tool_name == "ask_user_question":
                # The result is the answer a user typed: a user message,
                # which names its sender as a ``prompt`` event does
                # (:meth:`answer_given_by`, read once).
                answered_by = self._thread_local.answered_by
                self._thread_local.answered_by = ""
                if answered_by:
                    event["user"] = answered_by
            if isinstance(tool_input, dict):
                path = tool_input.get("file_path") or tool_input.get("path")
                if path:
                    event["path"] = str(path)
                start_line = tool_input.get("start_line")
                if isinstance(start_line, int) and start_line >= 1:
                    event["start_line"] = start_line
            if not is_error:
                room = MAX_EVENT_ROW_CHARS - _SENT_EVENT_REST_CHARS - len(json.dumps(event))
                images = self._collect_result_images(str(content), tool_input, started, room)
                if images:
                    event["images"] = images
            self.broadcast(event)

    def _task_work_dir(self) -> str:
        """Best-effort working directory of the current task.

        Duck-typed lookup through the agent registered for the task
        (``RelentlessAgent`` and its subclasses expose ``work_dir``);
        answers ``""`` when no task/agent is known, in which case
        relative image paths are resolved against the process cwd.

        Returns:
            The task's work dir, or ``""`` when unknown.
        """
        state = agent_state.get(self._task_key())
        agent = state.agent if state is not None else None
        work_dir = getattr(agent, "work_dir", "") or ""
        return str(work_dir)

    def _collect_result_images(
        self, content: str, tool_input: Any, started: float | None, room: int,
    ) -> list[dict[str, str]]:
        """Embed images a tool call generated as base64 display payloads.

        Scans the tool's return text — plus the call's ``file_path`` /
        ``path`` argument, covering ``screenshot(file_path=...)`` and
        ``Write`` of an SVG — for image-file paths, and keeps only
        files that were created or modified while this tool call ran
        (file mtime >= the ``tool_call`` broadcast time minus slack).
        The recency gate keeps images that are merely *mentioned* — an
        ``ls`` of an old assets directory, a grep hit on ``logo.png``
        — out of the event panel.  The bytes are embedded (not linked)
        because worktree runs delete the file's directory after the
        merge, which would break transcript replays.  A per-task byte
        budget (``_MAX_TASK_IMAGE_B64_BYTES``) stops embedding before
        the task's replayed event list outgrows the replay frame
        budget, and *room* keeps the event's row within the length a
        replay loads (``MAX_EVENT_ROW_CHARS``): a longer row is
        replayed as a note, without the tool's name, text or status.

        Args:
            content: The tool's full return text (untruncated).
            tool_input: The originating tool input dict when available.
            started: Wall-clock time of the pairing ``tool_call``
                broadcast, or ``None`` when this result has no pairing
                call (then the short fallback window applies).
            room: The characters the event's row has left for its
                pictures.

        Returns:
            Up to ``_MAX_RESULT_IMAGES`` dicts with ``path`` (as the
            tool named it), ``mime``, and ``b64`` keys, oldest mention
            first.  Empty when nothing qualifies.
        """
        candidates: list[str] = []
        if isinstance(tool_input, dict):
            for key in ("file_path", "path"):
                arg = tool_input.get(key)
                if isinstance(arg, str) and arg:
                    candidates.append(arg)
        candidates.extend(_extract_image_path_candidates(content))
        candidates = [
            c for c in candidates if os.path.splitext(c)[1].lower() in _IMAGE_MIME_BY_EXT
        ]
        if not candidates:
            return []
        if started is not None:
            cutoff = started - _RESULT_IMAGE_RECENCY_SLACK_SECS
        else:
            cutoff = time.time() - _RESULT_IMAGE_FALLBACK_WINDOW_SECS
        work_dir = self._task_work_dir()
        images: list[dict[str, str]] = []
        seen: set[str] = set()
        for candidate in candidates:
            path = candidate
            if not os.path.isabs(path) and work_dir:
                path = os.path.join(work_dir, path)
            try:
                resolved = Path(path).resolve()
                key = str(resolved)
                if key in seen:
                    continue
                seen.add(key)
                image = {
                    "path": candidate,
                    "mime": _IMAGE_MIME_BY_EXT[os.path.splitext(candidate)[1].lower()],
                    "b64": "",
                }
                # Bytes whose base64 (4 characters per 3) fits the row
                # beside the entry's path and type.
                limit = min(_MAX_RESULT_IMAGE_BYTES, (room - _row_chars(image)) // 4 * 3)
                data = _read_fresh_image(resolved, cutoff, limit) if limit > 0 else None
            except (OSError, ValueError):  # ValueError: a NUL or lone surrogate in the text
                logger.debug("Skipping unreadable result image", exc_info=True)
                continue
            if data is None:
                continue
            image["b64"] = base64.b64encode(data).decode("ascii")
            size = _row_chars(image)
            if size > room or not locked_call(
                self._lock, self._reserve_image_budget, self._task_key(), len(image["b64"]),
            ):
                logger.debug("No room left for the image %s", candidate)
                continue
            room -= size
            images.append(image)
            if len(images) >= _MAX_RESULT_IMAGES:
                break
        return images

    def sent_file_previews(
        self, entries: list[dict[str, Any]], key: str, event: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return what a transcript shows of the files a message was sent with.

        A picture the chat page can draw is embedded the way a tool
        result's pictures are (``images``: ``path``, here the file's
        name, ``mime`` and ``b64``), so the page draws both alike and a
        replay hands it out lazily (``server._lazy_replay_images``).
        Any other file is named only (``files``: ``name`` and
        ``mime``): its bytes are the agent's, not the transcript's.  So
        is a picture larger than a tool result's may be
        (``_MAX_RESULT_IMAGE_BYTES``), and one that would take the
        event past ``_MAX_SENT_IMAGES_B64_BYTES``, its row past the
        length a replay loads (``MAX_EVENT_ROW_CHARS``) or the task
        *key* past ``_MAX_TASK_IMAGE_B64_BYTES``.  A file whose name
        that row has no room for either is left out: a replay cuts the
        text of a longer row and drops what else it holds.

        The base64 text is measured, never decoded, so the caller may
        hold ``STATE_LOCK``.

        Args:
            entries: The wire entries of the files
                (``task_runner.wire_entries``): base64 ``data``,
                ``mimeType`` and ``name``.
            key: The task that records the event and is charged for its
                pictures; ``""`` for an event that is only shown.  A
                task that has ended keeps no count
                (``_reserve_image_budget``): the pictures of a ``/ask``
                about it are bounded per message only, and its replay
                hands them out as handles.
            event: The event the result is added to, when it holds the
                message's text too (a ``prompt`` echo): the previews
                share its row with what it holds already.

        Returns:
            ``images`` and ``files``, each left out when empty: ``{}``
            for a message sent without files.
        """
        images: list[dict[str, str]] = []
        files: list[dict[str, str]] = []
        # What the event's row has left for the previews.
        room = MAX_EVENT_ROW_CHARS - _SENT_EVENT_REST_CHARS
        if event is not None and entries:
            room -= len(json.dumps(event))
        embedded = 0
        for entry in entries:
            name, data = entry.get("name"), entry.get("data")
            name = name if isinstance(name, str) else ""
            mime = entry.get("mimeType", "").lower()
            image = {"path": name, "mime": mime, "b64": data}
            if (
                mime in _INLINE_IMAGE_MIMES
                and isinstance(data, str)
                # The bytes the text decodes to: its padding is none.
                and 0 < len(data) * 3 // 4 - data[-2:].count("=") <= _MAX_RESULT_IMAGE_BYTES
                and embedded + len(data) <= _MAX_SENT_IMAGES_B64_BYTES
                and (size := _row_chars(image)) <= room
                and locked_call(self._lock, self._reserve_image_budget, key, len(data))
            ):
                embedded += len(data)
                room -= size
                images.append(image)
                continue
            chip = {"name": name, "mime": mime}
            if (size := _row_chars(chip)) <= room:
                room -= size
                files.append(chip)
        previews: dict[str, Any] = {}
        if images:
            previews["images"] = images
        if files:
            previews["files"] = files
        return previews

    def token_callback(self, token: str) -> None:
        """Broadcast a streamed token as a delta event.

        Args:
            token: The text token to broadcast.
        """
        self._check_stop()
        if token:
            delta_type = (
                "thinking_delta" if self._current_block_type == "thinking" else "text_delta"
            )
            self.broadcast({"type": delta_type, "text": token})

    def thinking_callback(self, is_start: bool) -> None:
        """Handle thinking-block boundary events.

        Sets ``_current_block_type`` so that subsequent ``token_callback``
        tokens are routed to the thinking panel, and broadcasts
        ``thinking_start`` / ``thinking_end`` events.

        Args:
            is_start: ``True`` when a thinking block starts, ``False`` when it ends.
        """
        if is_start:
            self._current_block_type = "thinking"
            self.broadcast({"type": "thinking_start"})
        else:
            self._current_block_type = ""
            self.broadcast({"type": "thinking_end"})

    def _format_tool_call(
        self,
        name: str,
        tool_input: dict[str, Any],
        call_id: Any = None,
    ) -> None:
        """Broadcast a ``tool_call`` event for *name*.

        Args:
            name: The tool's name.
            tool_input: The call's arguments (rendered into the event's
                ``path`` / ``command`` / ``content`` / diff fields).
            call_id: The agent's per-call id
                (``kiss.core.tool_interrupt.ToolCallToken.call_id``),
                stamped as ``callId`` so the panel's Stop button can
                name exactly this call in its ``interruptTool`` command.
        """
        locked_call(self._lock, self._mark_tool_call_started, self._task_key())
        file_path, lang = extract_path_and_lang(tool_input)
        event: dict[str, Any] = {"type": "tool_call", "name": name}
        if isinstance(call_id, int) and not isinstance(call_id, bool):
            event["callId"] = call_id
        if file_path:
            event["path"] = file_path
            event["lang"] = lang
        if desc := tool_input.get("description"):
            event["description"] = str(desc)
        if command := tool_input.get("command"):
            event["command"] = str(command)
        if content := tool_input.get("content"):
            event["content"] = str(content)
        old_string = tool_input.get("old_string")
        new_string = tool_input.get("new_string")
        if old_string is not None:
            event["old_string"] = str(old_string)
        if new_string is not None:
            event["new_string"] = str(new_string)
        extras = extract_extras(tool_input)
        if extras:
            event["extras"] = extras
        self.broadcast(event)
