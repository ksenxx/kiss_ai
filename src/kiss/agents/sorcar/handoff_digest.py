# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Scripted digest of a session's trajectory for the hand-off summarizer.

When a session ends before the task does (context limit, budget, an
exception), the next session continues from a summary of what the
first one did.  That summary used to be written by a Read/Bash-equipped
model that sliced the trajectory JSON with ``python3 -c`` in 6 to 11
calls ($1.2 to $1.8 per hand-off in the 7-day audit of 2026-10-24).
The facts it was digging for are mechanical: :func:`handoff_digest`
extracts them here (the task text, the ``summary`` texts, the
files written with their top-level symbols, the open errors and the
last tool calls with the first line of each result), and the model
writes the narrative in one tool-less call.

The trajectory is the executor's ``messages`` list (:attr:`KISSAgent.messages`):
a ``model`` message records each tool call as a ```` ```python name(k=v) ``` ````
block and the following ``user`` message carries the results as
``[name]: text`` paragraphs, with the length of each result in its
``result_lengths`` key (a record written before the key existed has none).
A progress summary is the model's ``summary(description=...)`` call or,
where the provider's small model writes the summaries
(:mod:`kiss.agents.sorcar.step_summaries`), a ``user`` message that
opens with :data:`SUMMARY_NOTE_HEAD`; :func:`steps_digest` is the record
of the steps that model writes one from.
"""

from __future__ import annotations

import ast
import os
import re
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISREG
from typing import Any

from kiss.agents.sorcar.task_digest import clip

TASK_CHARS = 3000
"""Characters of the task text (the first user message) kept."""
RESULT_CHARS = 300
"""Characters of a tool result kept in the tool-call list."""
ERROR_CHARS = 600
"""Characters of a failing tool result kept in the open-errors list."""
SUMMARY_CHARS = 1500
"""Characters kept of a ``summary`` text older than the ones :data:`SUMMARIES_CHARS` keeps whole."""
SUMMARIES_CHARS = 40_000
"""Characters of ``summary`` texts kept whole, counted from the newest one back."""
ARG_CHARS = 120
"""Characters of an argument kept in the title of a call."""
HANDOFF_ARG_CHARS = 400
"""Characters of an argument kept in the call lists of a hand-off: a command to run again."""
STEP_WORDS_CHARS = 400
"""Characters of the model's own words kept per step of a :func:`steps_digest`."""
STEP_ARG_CHARS = 600
"""Characters of an argument kept in a call of a :func:`steps_digest`: what an edit wrote."""
STEP_RESULT_HEAD = 500
"""Characters of the start of a tool result kept in a :func:`steps_digest`."""
STEP_RESULT_TAIL = 1000
"""Characters of the end of a tool result kept in a :func:`steps_digest`.

A test run, a build and a failing command state their verdict last.
Written from the first :data:`RESULT_CHARS` characters of each result
and :data:`ARG_CHARS` of each argument, the small model's summaries of
nine runs of the shared bench (2026-12-19) conveyed 42% of the key
facts of their steps and the task model's own summaries 85% (one blind
judge, the same 27 comparisons); from these clips and the prompt of
:mod:`~kiss.agents.sorcar.step_summaries`, 73%.  The record of ten
steps is some 5k tokens then, a twentieth of a cent at the small
model's input price.
"""
STEP_WORDS_LABEL = "Written before this step's calls ran: "
"""Opens the model's own words in a block of a :func:`steps_digest`.

The words of a reply precede its tool calls: a count or a total in them
is the state the step started from.  Read as the step's title, they had
the summary's writer report that state as the outcome of the step's calls.
"""
SUMMARY_NOTE_HEAD = (
    "[Harness: summary of your steps since the previous summary, shown to the user. It stays "
    "in your context when older tool outputs are compacted. Continue the task.]\n"
)
"""Opens the ``user`` message that carries a progress summary the harness wrote."""
LAST_CALLS = 40
LAST_ERRORS = 5
MAX_WRITTEN_FILES = 40
_CALL_BLOCK = re.compile(r"```python\n(.*?)\n```", re.S)
type Span = tuple[int, int]
"""Start and end of a result in the text of its results message."""
_ERROR_MARKS = ("Traceback (most recent call last)", "FAILED", "REFUSED")


@dataclass
class ToolCall:
    """One recorded tool call: its name, keyword arguments and result text."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: str = ""

    @property
    def is_error(self) -> bool:
        """Whether the result reads as a failure (an ``Error`` prefix, a traceback, a refusal)."""
        return self.result.startswith("Error") or any(m in self.result for m in _ERROR_MARKS)


def _parse_call(source: str) -> ToolCall | None:
    """Parse the one-line ``name(k=v, ...)`` repr the trajectory records for a call.

    A model message is the model's prose followed by the reprs of its
    calls, so a python block may also be a snippet the model wrote. The
    repr is one line: a single whitespace-free tool name (an identifier,
    dotted, or with the ``-`` an MCP tool name may carry) and a keyword-only
    argument list; anything else (several lines, positional arguments, an
    assignment or expression around the call) yields ``None``. A one-line
    block whose argument list does not parse is a call the executor refused
    for its malformed name and keeps the text before its ``(`` as name.
    """
    source = source.strip()
    name, paren, arguments = source.partition("(")
    name = name.strip()
    if "\n" in source or not paren:
        return None
    try:
        node = ast.parse("f(" + arguments, mode="eval").body
    # MemoryError, RecursionError: the parser's stack gave out on a deep expression.
    except (SyntaxError, MemoryError, RecursionError):
        return ToolCall(name or "?")
    if not isinstance(node, ast.Call) or node.args or len(name.split()) != 1:
        return None
    try:
        args = {str(kw.arg): ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
        # Printed once here: an integer past the interpreter's digit limit
        # evaluates (``0x...``) and raises ValueError when a title is made of it.
        repr(args)
    except (ValueError, TypeError, RecursionError):
        args = {}
    return ToolCall(name, args)


def _recorded_run(calls: list[ToolCall], text: str, lengths: Any) -> tuple[int, list[Span]] | None:
    """Return the run of trailing calls the recorded result *lengths* count, with its spans.

    Returns:
        The index of the run's first call and the span of each of its
        results in *text*; ``None`` when *lengths* is not the record of
        these paragraphs: the message has no ``result_lengths``, or the
        trailing calls are not the ones that ran.
    """
    if not isinstance(lengths, list) or not 0 < len(lengths) <= len(calls):
        return None
    first = len(calls) - len(lengths)
    spans: list[Span] = []
    position = 0
    for call, length in zip(calls[first:], lengths, strict=True):
        header = f"\n\n[{call.name}]: " if spans else f"[{call.name}]: "
        # A length below zero would step back, to an earlier paragraph of the same tool.
        if not isinstance(length, int) or length < 0 or not text.startswith(header, position):
            return None
        start = position + len(header)
        position = start + length
        spans.append((start, position))
    return (first, spans) if position == len(text) else None


def _result_spans(names: list[str], text: str) -> list[Span] | None:
    """Return the span of each name's ``[name]: text`` paragraph body in *text*, in order.

    ``None`` when a name's paragraph is missing.
    """
    spans = []
    position = 0
    for index, name in enumerate(names):
        start = text.find(f"[{name}]: ", position)
        if start < 0:
            return None
        start += len(name) + 4
        end = len(text)
        if index + 1 < len(names):
            end = text.find(f"\n\n[{names[index + 1]}]: ", start)
            if end < 0:
                return None
        spans.append((start, end))
        position = end
    return spans


def _scanned_run(calls: list[ToolCall], text: str) -> tuple[int, list[Span]] | None:
    """Return the longest run of trailing calls whose paragraphs all appear in *text*, in order.

    The reading of a record without result lengths.  A result ends where
    the next call's paragraph first starts, so one that itself holds
    such a paragraph is cut there.

    Returns:
        As :func:`_recorded_run`; ``None`` when no run matches.
    """
    for first in range(len(calls)):
        spans = _result_spans([call.name for call in calls[first:]], text)
        if spans is not None:
            return first, spans
    return None


def _attach_results(calls: list[ToolCall], message: dict[str, Any]) -> list[ToolCall]:
    """Fill ``call.result`` of *calls* from the ``[name]: text`` paragraphs of *message*.

    The executor appends the reprs of the calls it ran after the model's
    prose, so a prose snippet that parses as a call comes before them
    and has no paragraph: the results belong to a run of trailing calls
    (:func:`_recorded_run`, else :func:`_scanned_run`), and the calls
    before that run are dropped.  When no run matches (*message* is not
    a results message), every call is kept without a result.

    Returns:
        The calls that ran.
    """
    text = message["content"]
    run = _recorded_run(calls, text, message.get("result_lengths")) or _scanned_run(calls, text)
    if run is None:
        return calls
    first, spans = run
    for call, (start, end) in zip(calls[first:], spans, strict=True):
        call.result = text[start:end]
    return calls[first:]


def parse_tool_calls(messages: list[dict[str, Any]]) -> list[ToolCall]:
    """Return every tool call of a trajectory, in order, with its result.

    Args:
        messages: The executor's ``messages`` list.
    """
    calls: list[ToolCall] = []
    pending: list[ToolCall] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if message.get("role") == "model":
            calls.extend(pending)
            parsed = (_parse_call(block) for block in _CALL_BLOCK.findall(content))
            pending = [call for call in parsed if call is not None]
        elif message.get("role") == "user" and pending:
            calls.extend(_attach_results(pending, message))
            pending = []
    return calls + pending


def summary_notes(messages: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """Return ``(index, text)`` of every harness-written progress summary of a trajectory.

    Args:
        messages: The executor's ``messages`` list.
    """
    notes = []
    for index, message in enumerate(messages):
        content = message.get("content")
        if (
            message.get("role") == "user"
            and isinstance(content, str)
            and content.startswith(SUMMARY_NOTE_HEAD)
        ):
            notes.append((index, content[len(SUMMARY_NOTE_HEAD) :]))
    return notes


def _both_ends(text: str, head: int, tail: int) -> str:
    """Return *text* without its middle when it is longer than *head* + *tail* characters."""
    if len(text) <= head + tail:
        return text
    return f"{text[:head]} …[{len(text) - head - tail} chars left out]… {text[-tail:]}"


def steps_digest(messages: list[dict[str, Any]], first_step: int = 1) -> str:
    """Return one block per model reply of *messages*: its words, its calls, each result's ends.

    What a progress summary of those steps is written from: the
    model's own words (the text before its first tool call, without
    the usage footer) behind :data:`STEP_WORDS_LABEL`, then one line
    per tool call with :data:`STEP_ARG_CHARS` characters of each
    argument and the first :data:`STEP_RESULT_HEAD` and the last
    :data:`STEP_RESULT_TAIL` characters of its result.

    Args:
        messages: A slice of the executor's ``messages`` list.
        first_step: The step of the session the first reply of the slice was.

    Returns:
        The blocks, numbered from *first_step* and separated by blank
        lines; ``""`` when *messages* holds no model reply.
    """
    blocks: list[str] = []
    for index, message in enumerate(messages):
        content = message.get("content")
        if message.get("role") != "model" or not isinstance(content, str):
            continue
        words = content.partition("```python\n")[0].partition("\n```text\n")[0]
        lines = [f"Step {first_step + len(blocks)}:"]
        if words.strip():
            lines.append(STEP_WORDS_LABEL + clip(" ".join(words.split()), STEP_WORDS_CHARS))
        # The results are in the message that follows, when it is the user's.
        answer = [m for m in messages[index + 1 : index + 2] if m.get("role") == "user"]
        for call in parse_tool_calls([message, *answer]):
            result = _both_ends(call.result.strip(), STEP_RESULT_HEAD, STEP_RESULT_TAIL)
            lines.append(f"- {_call_title(call, STEP_ARG_CHARS)} -> {result}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _python_symbols(path: Path) -> list[str]:
    """Return the top-level function and class names of a Python file (``[]`` if unparsable).

    Only a regular file is read, and the check is made on the open file:
    a background job can put a FIFO in the place of the file the caller
    saw, and a read of that waits for a writer that never comes.
    """
    # Without blocking: opening a FIFO waits for its writer too.
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return []
    try:
        if not S_ISREG(os.fstat(fd).st_mode):
            return []
        with open(fd, encoding="utf-8", errors="replace", closefd=False) as file:
            tree = ast.parse(file.read())
    # MemoryError, RecursionError: the parser's stack gave out on deep source.
    except (OSError, SyntaxError, ValueError, MemoryError, RecursionError):
        return []
    finally:
        os.close(fd)
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            names.append(node.name)
    return names


def describe_written_files(paths: Collection[Path]) -> list[str]:
    """Return one line per written file: path, size and (for Python) its top-level symbols.

    Args:
        paths: Files the session wrote, listed in sorted order; missing
            ones are reported as deleted.
    """
    lines: list[str] = []
    for path in sorted(paths)[:MAX_WRITTEN_FILES]:
        # One stat call: a file can vanish between an existence check and a
        # second stat (a background job or a sibling sub-agent deleting it).
        try:
            info = path.stat()
        except OSError:
            info = None
        if info is None or not S_ISREG(info.st_mode):
            lines.append(f"- {path} (no longer exists)")
            continue
        line = f"- {path} ({info.st_size:,} bytes)"
        if path.suffix == ".py":
            symbols = _python_symbols(path)
            if symbols:
                line += ": " + ", ".join(symbols[:30])
        lines.append(line)
    if len(paths) > MAX_WRITTEN_FILES:
        lines.append(f"- (+{len(paths) - MAX_WRITTEN_FILES} more)")
    return lines


def _call_title(call: ToolCall, arg_chars: int = ARG_CHARS) -> str:
    """Return ``name(arg, ...)`` on one line, each argument cut to *arg_chars* characters."""
    parts = []
    for key, value in call.args.items():
        text = " ".join(str(value).split())
        parts.append(f"{key}={text[:arg_chars]}{'…' if len(text) > arg_chars else ''}")
    return f"{call.name}({', '.join(parts)})"


def _summary_texts(summaries: list[str]) -> list[str]:
    """Return *summaries* stripped, the newest ones whole and the older ones clipped.

    Counted from the newest back, the texts stay whole while they add up
    to at most :data:`SUMMARIES_CHARS`; each older one is clipped to
    :data:`SUMMARY_CHARS`.  A session writes one every ten steps, a
    median of nine by its end, and they are its own account of the
    steps the call list no longer shows: of the 415 hand-offs of the
    week before 2026-12-13, 356 came from a session with more than
    three, and 61% of the texts were longer than the clip.
    """
    texts = [text.strip() for text in summaries]
    spent = 0
    for index in range(len(texts) - 1, -1, -1):
        spent += len(texts[index])
        if spent > SUMMARIES_CHARS:
            texts[index] = clip(texts[index], SUMMARY_CHARS)
    return texts


def handoff_digest(messages: list[dict[str, Any]], written_files: Collection[Path]) -> str:
    """Return the Markdown digest of a session the summarizer writes its narrative from.

    Every progress summary of the session is listed (:func:`_summary_texts`)
    and the newest :data:`LAST_CALLS` tool calls, their arguments cut to
    :data:`HANDOFF_ARG_CHARS` characters.

    Args:
        messages: The executor's ``messages`` list (its trajectory).
        written_files: Files the task has written so far.
    """
    calls = parse_tool_calls(messages)
    task = next(
        (str(m.get("content")) for m in messages if m.get("role") == "user"), "",
    )
    sections = [f"## Task\n{clip(task.strip(), TASK_CHARS)}"]

    summaries = [
        str(c.args["description"])
        for c in calls
        if c.name == "summary" and c.args.get("description")
    ]
    summaries += [text for _, text in summary_notes(messages)]
    if summaries:
        sections.append(
            f"## Progress summaries the session wrote (all {len(summaries)}, oldest first)\n"
            + "\n\n".join(_summary_texts(summaries))
        )

    written = describe_written_files(written_files)
    if written:
        sections.append("## Files written by the task\n" + "\n".join(written))

    errors = [c for c in calls if c.is_error][-LAST_ERRORS:]
    if errors:
        lines = [
            f"- {_call_title(c, HANDOFF_ARG_CHARS)}\n  {clip(c.result.strip(), ERROR_CHARS)}"
            for c in errors
        ]
        sections.append("## Last failing tool calls\n" + "\n".join(lines))

    recent = calls[-LAST_CALLS:]
    if recent:
        first = len(calls) - len(recent) + 1
        lines = [
            f"{first + i}. {_call_title(c, HANDOFF_ARG_CHARS)}"
            f" -> {clip(c.result.strip(), RESULT_CHARS)}"
            for i, c in enumerate(recent)
        ]
        sections.append(
            f"## Last {len(recent)} of {len(calls)} tool calls (oldest first)\n" + "\n".join(lines)
        )
    return "\n\n".join(sections) + "\n"
