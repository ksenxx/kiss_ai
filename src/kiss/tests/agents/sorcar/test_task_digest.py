# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of :mod:`kiss.agents.sorcar.task_digest` and of the
``/ask`` SEA's ``task_context`` tool built on it
(:mod:`kiss.agents.seas.ask.ask_sea`).

Tasks are persisted in the test session's real SQLite history
(``KISS_HOME`` is a temporary directory, see ``conftest.py``) and read
back through ``transcript_page`` / ``context``, so every digest branch
is exercised on real rows and events.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import yaml

from kiss.agents.seas.ask import ask_sea
from kiss.agents.seas.base.base_sea import WorkerSea
from kiss.agents.sorcar import task_digest
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import (
    _add_task,
    _append_chat_event,
    _flush_chat_events,
    _save_task_result,
)
from kiss.agents.sorcar.sea_commands import evaluate_sea
from kiss.core.tool_verdict import ALLOW
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    finish_body,
    serve,
    tool_call_body,
)

_NOW_MS = int(time.time() * 1000)


def _persist(
    prompt: str,
    events: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
    result: str = "",
) -> str:
    """Persist a task row with *events* (and an optional final result); return its id."""
    payload: dict[str, object] = {
        "model": "test-model",
        "work_dir": "/work/dir",
        # Relative to the real clock at call time (not the frozen module-level
        # _NOW_MS): the digest measures elapsed time against time.time(), so a
        # module imported long before the test ran would report "2 min".
        "startTs": int(time.time() * 1000) - 90_000,
    }
    payload.update(extra or {})
    task_id, _chat = _add_task(prompt, extra=payload)
    for ev in events:
        _append_chat_event(ev, task_id=task_id)
    _flush_chat_events(task_id)
    if result:
        _save_task_result(result, task_id=task_id)
    return task_id


def _running_task_events() -> list[dict[str, Any]]:
    """Events of a task that took steps, got steered, and answered two /ask questions."""
    return [
        {"type": "task_settings", "settings": {"model": "test-model"}},
        {"type": "system_prompt", "text": "SYSTEM TEXT MUST NOT APPEAR"},
        {"type": "prompt",
         "text": "## Previous tasks\nOLD CONTEXT MUST NOT APPEAR\n\nRun the benchmark"},
        {"type": "thinking_delta", "text": "Plan: "},
        {"type": "thinking_delta", "text": "run it."},
        {"type": "text_delta", "text": "Starting the run."},
        {"type": "usage_info", "text": "Steps: 1/100, Budget: $0.10"},
        {"type": "tool_call", "name": "Bash", "callId": 1,
         "description": "start", "command": "python bench.py --status"},
        {"type": "system_output", "text": "trial 1 done\n"},
        {"type": "system_output", "text": "trial 2 done\n" + "x" * 900},
        {"type": "tool_result", "content": "", "tool_name": "Bash"},
        {"type": "tool_call", "name": "summary", "callId": 2,
         "description": "First summary: started the run"},
        {"type": "tool_result", "content": "Summary recorded."},
        {"type": "prompt", "text": "/ask how many trials are done?"},
        {"type": "ask_answer", "question": "how many trials are done?",
         "text": "<p>2 of 10 trials are done.</p>", "success": True},
        {"type": "prompt", "text": "  please also report the cost  "},
        {"type": "ask_answer", "question": "second question", "text": "", "success": False},
        {"type": "tool_call", "name": "Edit", "callId": 3, "path": "paper.tex",
         "old_string": "old", "new_string": ""},
        {"type": "tool_result", "content": "Edit failed", "is_error": True},
        {"type": "usage_info", "text": "Steps: 3/100, Budget: $0.30"},
        {"type": "new_tab", "task_id": "child"},
        {"type": "custom_note", "text": "a note"},
        {"type": "text_delta", "text": "   \n"},
        {"type": "custom_empty"},
    ]


def _entries(text: str) -> list[str]:
    """Return the ``[i] ...`` entry lines of a digest."""
    return [ln for ln in text.splitlines() if ln.startswith("[")]


def test_context_lists_a_child_row_with_text_in_its_number_columns() -> None:
    """A sub-agent row whose ``cost`` and ``end_ts`` hold text is listed, as a running one.

    SQLite's dynamic typing lets a foreign tool store text there.
    ``float("n/a")`` raised out of the parent's whole ``/ask`` context,
    and a text ``end_ts`` read as finished although
    the row's own header (``end_ms``) says running (sweep 2026-11-11).
    """
    from kiss.agents.sorcar import persistence

    task_id = _persist("Run the benchmark", [])
    child = _persist("Run the tests", [], extra={"subagent": {"parent_task_id": task_id}})
    db = persistence._get_db()
    before = db.execute("SELECT cost, end_ts FROM task_history WHERE id = ?", (child,)).fetchone()
    db.execute("UPDATE task_history SET cost = 'n/a', end_ts = 'soon' WHERE id = ?", (child,))
    db.commit()
    try:
        (line,) = [ln for ln in task_digest.context(task_id).splitlines() if child in ln]
        assert line.startswith(f"[{child}] steps=0, cost=$0.00, started "), line
        assert line.endswith(", running"), line
        assert "Status: running" in task_digest.context(child)
    finally:
        # The history is the test session's, read by the tests that run
        # after this one in its process: the row leaves as it came.
        db.execute(
            "UPDATE task_history SET cost = ?, end_ts = ? WHERE id = ?", (*before, child),
        )
        db.commit()


def test_context_as_of_an_instant_reads_the_usage_of_the_children_it_lists() -> None:
    """What a child held at a past instant is looked up for the rows the section shows.

    The events of every finished child were queried, one query a child:
    of the side channels, which are counted, and of the workers the
    section leaves out between its first and last ones.
    """
    from kiss.agents.sorcar import persistence

    start = int(time.time() * 1000) - 600_000
    cut = start + 300_000
    parent = _persist("Fan out", [], extra={"startTs": start})
    # Each row grew after the cut (a late charge): by then it held what its event states.
    held = {"type": "usage_info", "text": "Steps: 5, Total tokens: 10,000, Budget: $0.5000, ",
            "total_steps": 5, "cost": "$0.5000", "ts": start + 30_000}
    over = {"startTs": start + 10_000, "endTs": start + 60_000, "steps": 9, "cost": 0.9}
    kinds: list[tuple[dict[str, Any], dict[str, Any]]] = [
        *[({}, over)] * 25,  # workers over by the cut: the first 2 and the last 19 are listed
        *[({"side_channel": True}, over)] * 3,
        ({}, over | {"endTs": cut + 1000}),  # running at the cut: the 20th of the last ones
        ({}, over | {"startTs": cut + 1000, "endTs": cut + 2000}),  # not started by the cut
    ]
    ids = [
        _persist("Part", [held], extra={"subagent": {"parent_task_id": parent} | sub} | columns,
                 result="done")
        for sub, columns in kinds
    ]
    listed, running = ids[:2] + ids[6:25], ids[28]
    statements: list[str] = []
    db = persistence._get_db()
    db.set_trace_callback(statements.append)
    try:
        past = task_digest.context(parent, as_of_ms=cut)
    finally:
        db.set_trace_callback(None)
    section = past.partition("== Sub-agent tasks (26) ==\n")[2].partition("\n\n")[0].splitlines()
    shown = [line[1:].partition("]")[0] for line in section if line.startswith("[")]
    assert shown == [*listed, running]
    assert section[4] == "... 4 earlier sub-agent tasks omitted ..."
    assert all(f"[{one}] steps=5, cost=$0.50, started " in past for one in listed)
    assert f"[{running}] steps=0, cost=$0.00, started " in past and ", running\n" in past
    assert f"[{ids[0]}] steps=9, cost=$0.90, started " in task_digest.context(parent)
    queried = [one for one in ids if any(f"'{one}'" in sql for sql in statements)]
    assert queried == listed


def test_context_of_a_finished_task_without_children() -> None:
    """A finished task shows its result and end time; a task without sub-agents says ``(none)``."""
    start = _NOW_MS - 3_700_000
    task_id = _persist(
        "Only a prompt", [{"type": "result", "text": "success: true\nsummary: done"}],
        extra={"startTs": start, "endTs": start + 3_661_000},
        result="Done: " + "r" * 300,
    )
    text = task_digest.context(task_id)
    assert "Status: finished (Done: " + "r" * 194 + " …[106 more chars])" in text
    finished = task_digest.context(_persist("Finish", [
        {"type": "tool_call", "name": "finish",
         "extras": {"success": True, "summary_in_html": "<p>ok</p>"}},
    ]))
    assert '[0] FINISH: {"success": true, "summary_in_html": "<p>ok</p>"}' in finished
    assert "Elapsed: 1 h 1 min 1 s" in text
    assert "Ended: " in text
    assert "Spend: not recorded yet" in text
    assert "== Sub-agent tasks (0) ==\n(none)\n" in text
    assert text.endswith(
        "== Transcript (1 entries, oldest first) ==\n[0] TASK RESULT: success: true\nsummary: done"
    )

    bare = task_digest.context(_persist("Nothing yet", []))
    assert "Transcript entries: 0" in bare
    assert "Last event:" not in bare
    assert bare.endswith("(no transcript entries yet)")

    # A legacy row without ``start_ts`` is timed from its insertion timestamp.
    legacy = task_digest.context(_persist("Legacy", [], extra={"startTs": 0}))
    assert "Started: unknown" not in legacy
    assert "Started: 20" in legacy and "Elapsed: 0 min " in legacy

    # A late charge (a reviewer's or a gate's, after the run) is persisted as
    # a textless ``usage_info`` carrying the new totals, which the spend
    # line must show instead of the earlier, smaller textual event.
    late = task_digest.context(_persist("Late charge", [
        {"type": "usage_info", "text": "Steps: 3/100, Budget: $1.0000/$5.00, "},
        {"type": "usage_info", "text": "", "total_tokens": 12345, "cost": "$2.0000",
         "cost_usd": 2.0, "total_steps": 4},
    ]))
    assert "Spend: Steps: 4, Total tokens: 12,345, Budget: $2.0000" in late
    assert "Budget: $1.0000" not in late
    # One whose totals are no figures (a damaged row's, a foreign tool's) is
    # passed over: the digest is rendered with the last spend that is one
    # (the conversion of the first of these raised out of both calls), an
    # empty or false counter like any other that is no integer (those were
    # shown as 0 steps or tokens, S14-R3).  One with a cost and no counters
    # counts none.
    textless = {"type": "usage_info", "text": ""}
    damaged = _persist("Damaged totals", [
        {"type": "usage_info", "text": "Steps: 3/100, Budget: $1.0000/$5.00, "},
        *(textless | totals for totals in (
            {"cost_usd": "unknown"}, {"cost_usd": float("nan")},
            {"cost_usd": 3.0, "total_steps": "x"}, {"cost_usd": 3.0, "total_tokens": [7]},
            {"cost_usd": 3.0, "total_steps": True}, {"cost_usd": 3.0, "total_steps": []},
            {"cost_usd": 3.0, "total_tokens": False}, {"cost_usd": 3.0, "total_tokens": None},
        )),
    ])
    for shown in (task_digest.context(damaged), task_digest.transcript_page(damaged, 0, 5)):
        assert "Spend: Steps: 3/100, Budget: $1.0000/$5.00, \n" in shown
    costed = task_digest.context(_persist("Cost only", [textless | {"cost_usd": 0.5}]))
    assert "Spend: Steps: 0, Total tokens: 0, Budget: $0.5000\n" in costed


def test_transcript_pages_filters_and_reports_errors() -> None:
    """``task_transcript`` pages, regex-filters with original indices, and errors cleanly."""
    task_id = _persist("Run the benchmark", _running_task_events())

    page = task_digest.transcript_page(task_id, 0, 4)
    assert "Entries 0..3 of 13:" in page
    assert [e[:4] for e in _entries(page)] == ["[0] ", "[1] ", "[2] ", "[3] "]
    assert page.endswith("... 9 more entries; call again with start=4.")
    rest = task_digest.transcript_page(task_id, 4, 400)
    assert "Entries 4..12 of 13:" in rest and rest.endswith("(end of transcript)")
    beyond = task_digest.transcript_page(task_id, 99, 5)
    assert "Entries " not in beyond
    assert beyond.endswith("Transcript entries: 13\n\n(end of transcript)")

    hits = task_digest.transcript_page(task_id, 0, 1, contains="TRIAL")
    assert "Entries containing 'TRIAL' from index 0: 1 shown, 1 more." in hits
    assert "\n[3] OUTPUT: trial 1 done\ntrial 2 done\n" + "x" * 474 + " …[426 more chars]\n" in hits
    assert hits.endswith("... 1 more entries; call again with start=4.")
    more = task_digest.transcript_page(task_id, 4, 10, contains="trial")
    assert [e[:4] for e in _entries(more)] == ["[7] "]
    assert more.endswith("(end of transcript)")
    # Terms are literal, any-of, and applied to the full text, not the clipped rendering.
    deep = task_digest.transcript_page(task_id, 0, 10, contains="|" + "x" * 900 + "|paper.tex")
    assert [e[:4] for e in _entries(deep)] == ["[3] ", "[10]"]
    regex_like = task_digest.transcript_page(task_id, 0, 10, contains="(a+)+$")
    assert _entries(regex_like) == []
    none = task_digest.transcript_page(task_id, 0, 10, contains="no such text anywhere")
    assert "0 shown, 0 more." in none and none.endswith("(end of transcript)")

    assert task_digest.transcript_page("") == "Error: no task id given."
    assert task_digest.transcript_page("no-such-task") == "Error: no task with id 'no-such-task'."
    empty = task_digest.transcript_page(_persist("Nothing yet", []), 0, 5, contains="x")
    assert empty.endswith("(no transcript entries yet)")


def test_transcript_of_a_finished_subagent_merges_extras_and_clips_per_kind() -> None:
    """A finished sub-agent's header names its parent and elapsed time; a tool call's
    ``extras`` join its top-level arguments (``lang`` is not one); a RESULT clips at
    500 chars while a 1500-char SUMMARY is kept whole (its limit is 4000)."""
    start = int(time.time() * 1000) - 125_000
    parent_id = _persist("Parent prompt", [])
    long_summary = "step " * 300
    task_id = _persist(
        "Sub task prompt",
        [
            {"type": "tool_call", "name": "Read", "path": "/work/dir/a.py",
             "lang": "python", "extras": {"max_lines": 40}},
            {"type": "tool_result", "content": "x" * 700, "is_error": True},
            {"type": "tool_call", "name": "summary", "description": long_summary},
        ],
        extra={"startTs": start, "endTs": start + 65_000,
               "subagent": {"parent_task_id": parent_id}},
    )
    page = task_digest.transcript_page(task_id)
    assert f"Sub-agent of task: {parent_id}" in page
    assert "Elapsed: 1 min 5 s" in page
    assert _entries(page) == [
        '[0] TOOL CALL Read({"path": "/work/dir/a.py", "max_lines": 40})',
        "[1] RESULT (error): " + "x" * 500 + " …[200 more chars]",
        f"[2] SUMMARY: {long_summary}",
    ]


def test_event_time_prefers_ts_and_falls_back_to_the_row_timestamp() -> None:
    """The ``Last event`` line uses the event's ``ts``; without one, the events row time."""
    # Measured from now, not from the module-level _NOW_MS: the digest computes the
    # age against time.time(), and a long test session ages _NOW_MS past 10 minutes.
    stamped = int(time.time() * 1000) - 600_000
    task_id = _persist("p", [
        {"type": "prompt", "text": "p"},
        {"type": "tool_call", "name": "Bash", "ts": stamped},
    ])
    assert f"Last event: {task_digest._fmt_ts(stamped)} (10 min " in task_digest.context(task_id)
    task = task_digest.load_task(task_id)
    assert task is not None
    last = task["events"][-1]
    assert task_digest._event_ms(last) == stamped
    last.pop("ts")
    assert task_digest._event_ms(last) == int(float(last["_timestamp"]) * 1000) > 0
    assert task_digest._event_ms({}) == 0
    assert task_digest._event_ms({"ts": "12.7"}) == 12
    assert task_digest._event_ms({"ts": "not-an-int", "_timestamp": 5.0}) == 0
    assert task_digest._event_ms({"ts": None, "_timestamp": "bad"}) == 0
    # A number that is no time (a foreign writer's Infinity, an integer no float
    # holds) counts as no time, and one past the calendar is shown as unknown:
    # neither takes the /ask context down.
    for unusable in (float("inf"), float("-inf"), 10**400):
        assert task_digest._event_ms({"ts": unusable}) == 0
        assert task_digest._event_ms({"_timestamp": unusable}) == 0
    endless = _persist("p", [{"type": "tool_call", "name": "Bash", "ts": float("inf")}])
    undated = task_digest.context(endless)
    assert "== Task ==" in undated and "Last event" not in undated
    far = _persist("p", [{"type": "tool_call", "name": "Bash", "ts": 1e300}])
    assert "Last event: unknown (0 min 0 s ago)" in task_digest.context(far)
    unstamped = _persist("p", [{"type": "tool_call", "name": "Bash"}])
    assert "Last event: " in task_digest.context(unstamped)
    assert task_digest.load_task("missing") is None


def _write(path: Path, text: str) -> None:
    """Write *text* to *path*, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_context_of_a_running_task_with_children_and_progress_log(tmp_path: Path) -> None:
    """``task_context`` is the header, the worker sub-agents, the tail of the
    progress log the task wrote and the whole transcript, oldest first."""
    # Logs in the work dir the task never wrote: not shown.
    _write(tmp_path / "PROGRESS.md", "# stale root log\nroot line\n")
    _write(tmp_path / "PROGRESS_LOG.md", "   \n")
    live_log = "# live log\nstep one\nstep two\n"
    _write(tmp_path / "tmp" / "PROGRESS.md", live_log)
    write_log = [
        {"type": "tool_call", "name": "Write", "path": str(tmp_path / "tmp" / "PROGRESS.md"),
         "content": live_log},
        {"type": "tool_result", "content": "Successfully wrote the log"},
    ]
    task_id = _persist(
        "Run the benchmark", _running_task_events() + write_log, extra={"work_dir": str(tmp_path)},
    )
    worker = _persist(
        "Review the diff of module x carefully",
        [{"type": "tool_call", "name": "Read", "path": "x.py"}],
        extra={"subagent": {"parent_task_id": task_id}, "endTs": _NOW_MS - 1000,
               "steps": 4, "cost": 1.234},
        result="  All   good\nno issues  ",
    )
    running_worker = _persist(
        "Run the tests", [], extra={"subagent": {"parent_task_id": task_id}, "startTs": 0},
    )
    side = _persist(
        "how many trials are done?", [],
        extra={"subagent": {"parent_task_id": task_id, "side_channel": True}},
    )
    text = ask_sea.task_context(task_id)
    head, _, rest = text.partition("== Sub-agent tasks (2) ==\n")
    assert head.startswith("== Task ==\n" + f"Task id: {task_id}\n")
    assert "Task prompt: Run the benchmark" in head and "Model: test-model" in head
    assert "Status: running" in head and f"Work dir: {tmp_path}" in head
    assert "Elapsed: 1 min" in head and "Spend: Steps: 3/100, Budget: $0.30" in head
    assert "Last event: " in head and " ago)" in head
    assert "Now: " in head and "UTC (local: " in head
    assert "OLD CONTEXT MUST NOT APPEAR" not in text
    assert "SYSTEM TEXT MUST NOT APPEAR" not in text
    assert "NEW_TAB" not in text and "USAGE_INFO" not in text
    children, _, rest = rest.partition("== Progress log written by the task (newest entries) ==\n")
    assert (
        f"[{worker}] steps=4, cost=$1.23, started " in children
        and ", finished: All good no issues\n    task: Review the diff of module x carefully"
        in children
    )
    # ``startTs: 0`` (a legacy row) falls back to the row's insertion time.
    row = task_digest.load_task(running_worker)
    assert row is not None and int(row["start_ts"] or 0) == 0
    created = task_digest._fmt_ts(int(float(row["timestamp"]) * 1000))
    assert (
        f"[{running_worker}] steps=0, cost=$0.00, started {created}, running\n"
        "    task: Run the tests" in children
    )
    assert task_digest._fmt_ts(0) == "unknown"
    assert side not in children
    log, _, transcript = rest.partition("== Transcript (15 entries, oldest first) ==\n")
    assert log == "# live log\nstep one\nstep two\n\n"
    assert "root line" not in text
    # Whitespace-only streamed text and a text-less event leave no entry.
    entries = _entries(transcript)
    assert len(entries) == 15
    assert entries[0] == "[0] THOUGHT: Plan: run it."
    assert entries[1] == "[1] ASSISTANT: Starting the run."
    assert entries[2] == (
        '[2] TOOL CALL Bash({"description": "start", "command": "python bench.py --status"})'
    )
    assert "[4] RESULT: " in transcript
    assert entries[5] == "[5] SUMMARY: First summary: started the run"
    assert entries[6] == "[6] RESULT: Summary recorded."
    assert entries[7] == "[7] ASK ANSWER: Q: how many trials are done?"
    assert "\nA: <p>2 of 10 trials are done.</p>\n[8] USER: please also report the cost\n" in text
    assert "[9] ASK ANSWER: Q: second question\nA: (no answer)\n" in transcript
    assert entries[10] == (
        '[10] TOOL CALL Edit({"path": "paper.tex", "old_string": "old", "new_string": ""})'
    )
    assert "[11] RESULT (error): Edit failed" in transcript
    assert entries[12] == "[12] CUSTOM_NOTE: a note"
    assert entries[13].startswith("[13] TOOL CALL Write(")
    assert transcript.endswith("[14] RESULT: Successfully wrote the log")
    assert "elided" not in text


def test_context_keeps_the_newest_entries_within_the_budget(tmp_path: Path) -> None:
    """Over budget, whole transcript entries go oldest first (marked, multi-line
    entries never split) and the progress log keeps its newest lines within its
    own limit; an unknown task or no work dir is handled."""
    log_text = "\n".join(f"log line {i}" for i in range(2000))
    _write(tmp_path / "PROGRESS.md", log_text)
    events: list[dict[str, Any]] = [{"type": "prompt", "text": "p"}]
    for i in range(400):
        events.append({"type": "tool_result", "content": f"result {i}\n" + "y" * 300})
    write_log = [
        {"type": "tool_call", "name": "Write", "path": str(tmp_path / "PROGRESS.md"),
         "content": log_text},
        {"type": "tool_result", "content": "Successfully wrote the log"},
    ]
    writer = _persist("p", events[:1] + write_log + events[1:], extra={"work_dir": str(tmp_path)})

    text = task_digest.context(writer)
    assert len(text) <= task_digest.MAX_CONTEXT_CHARS
    log = text.partition("(newest entries) ==\n")[2].partition("\n\n== Transcript")[0]
    assert log.startswith("[older progress-log entries elided]\nlog line ")
    assert log.endswith("log line 1999") and len(log) <= 8_000
    # A task that never wrote the work dir's log is shown none.
    task_id = _persist("p", events, extra={"work_dir": str(tmp_path)})
    text = task_digest.context(task_id)
    assert len(text) <= task_digest.MAX_CONTEXT_CHARS
    assert "Progress log" not in text
    transcript = text.partition("(400 entries, oldest first) ==\n")[2]
    marker, _, kept = transcript.partition("\n")
    elided = int(marker.removeprefix("[... ").removesuffix(" older entries elided ...]"))
    assert 200 < elided < 300
    assert kept.startswith(f"[{elided}] RESULT: result {elided}\n" + "y" * 300 + "\n")
    assert kept.endswith("[399] RESULT: result 399\n" + "y" * 300)
    # Adding one more entry (and the marker it still needs) would have overflowed.
    one_more = len(f"[{elided - 1}] RESULT: result {elided - 1}\n" + "y" * 300) + 1
    assert len(text) + one_more > task_digest.MAX_CONTEXT_CHARS

    # Exact-fit boundaries: the marker line counts against the budget, and
    # entry 0 needs no marker.  The header carries the clock (Elapsed, Last
    # event, Now), so its length is re-measured from each result instead of
    # being fixed once.
    transcript_header = "== Transcript (400 entries, oldest first) ==\n"
    head_len = len(text.partition(transcript_header)[0]) + len(transcript_header)

    def transcript_within(tail_chars: int) -> str:
        """Transcript of ``context()`` given a budget of the header plus *tail_chars*.

        Retried when the clock moved the header's length between the budget
        computation and the call (e.g. ``Elapsed: 0 min 9 s`` -> ``0 min 10 s``).
        """
        nonlocal head_len
        for _ in range(10):
            result = task_digest.context(task_id, max_chars=head_len + tail_chars)
            got_head, _, tail = result.partition(transcript_header)
            if len(got_head) + len(transcript_header) == head_len:
                return tail
            head_len = len(got_head) + len(transcript_header)
        raise AssertionError("the header length never settled")

    block = len("[399] RESULT: result 399\n" + "y" * 300)
    two = len("[... 398 older entries elided ...]\n") + 2 * block + 1
    tail = transcript_within(two)
    assert tail.startswith("[... 398 older entries elided ...]\n[398] RESULT")
    assert len(tail) == two
    assert transcript_within(two - 1).startswith(
        "[... 399 older entries elided ...]\n[399] RESULT"
    )
    unlimited = task_digest.context(task_id, max_chars=10**9).partition(transcript_header)[2]
    assert unlimited.startswith("[0] RESULT: result 0\n") and "elided ...]" not in unlimited
    assert transcript_within(len(unlimited)) == unlimited
    assert transcript_within(len(unlimited) - 1).startswith(
        "[... 1 older entries elided ...]\n[1] RESULT"
    )

    # The newest entry is kept whole even when it alone overflows the budget.
    tight = task_digest.context(task_id, max_chars=10)
    assert tight.endswith(
        "[... 399 older entries elided ...]\n[399] RESULT: result 399\n" + "y" * 300
    )
    # The sub-agent section is bounded as well: 200 worker children (each
    # with a full-length task and result) and no transcript entries list
    # the first 2 and the last 20 children around a count of the omitted ones.
    parent = _persist("Parent", [], extra={"work_dir": ""})
    kids = [
        _persist("k" * 160, [],
                 extra={"subagent": {"parent_task_id": parent}, "endTs": _NOW_MS - 1000},
                 result=f"r{i} " + "z" * 300)
        for i in range(200)
    ]
    text = task_digest.context(parent)
    assert "finished: r199 zzz" in text
    assert len(text) <= task_digest.MAX_CONTEXT_CHARS
    section = text.partition("== Sub-agent tasks (200) ==\n")[2].partition("\n\n== Transcript")[0]
    listed = [k for k in kids if f"[{k}]" in section]
    assert listed == kids[:2] + kids[-20:]
    assert "\n... 178 earlier sub-agent tasks omitted ...\n" in section
    assert ask_sea.task_context("no-such-task") == "Error: no task with id 'no-such-task'."
    assert ask_sea.task_context("") == "Error: no task id given."
    bare = task_digest.context(_persist("Nothing yet", [], extra={"work_dir": ""}))
    assert "Progress log" not in bare
    assert bare.endswith("oldest first) ==\n(no transcript entries yet)")
    assert task_digest.progress_log_tail({"events": [], "work_dir": ""}) == ""
    # The log is rebuilt from the task's own calls: a file gone since does not matter.
    missing = [{**write_log[0], "path": str(tmp_path / "missing" / "PROGRESS.md")}, write_log[1]]
    assert task_digest.progress_log_tail({"events": missing, "work_dir": ""}).endswith(
        "\nlog line 1999")
    # The log tail, marker included, never exceeds its limit: the cut moves to
    # the next line start, or into the last line when no line start fits.
    logged = task_digest.load_task(writer)
    assert logged is not None
    marker = "[older progress-log entries elided]\n"
    assert task_digest.progress_log_tail(logged, limit=len(marker) + 5) == marker + " 1999"
    assert task_digest.progress_log_tail(logged, limit=len(marker) + 20) == (
        marker + "log line 1999"
    )
    assert task_digest.progress_log_tail(logged, limit=len(marker) + 28) == (
        marker + "log line 1998\nlog line 1999"
    )
    assert task_digest._tail("aaa\nbb", 5, "M") == "M\nbb"
    assert task_digest._tail("a\nbb\n", 4, "M") == "M\nb\n"
    assert task_digest._tail("ab", 2, "M") == "ab"
    assert task_digest._tail("abc", 2, "M") == "M\n"


def test_ask_agent_has_only_task_context_and_finish_and_answers_from_it(tmp_path: Path) -> None:
    """A real ReAct loop configured from the ``/ask`` SEA ``settings()`` offers
    exactly ``task_context`` and ``finish`` (no built-in tools at all),
    receives the playbook as the system-prompt suffix, gets the real
    context back as a tool result and finishes with the answer.

    The run is configured the way the daemon configures it
    (``evaluate_sea`` on the SEA): the ``WorkerSea`` flags, the
    ``none`` tool profile (from which the daemon derives
    ``append_basic_tools=False``), the ``system_prompt`` method as the
    system-prompt hook (it replaces the assembled prompt), the ``tools``
    method as the tools hook and ``prompt(task)`` with ``{task_id}``
    filled in as the task.
    """
    task_id = _persist("Run the benchmark", _running_task_events())
    answer = "<p>2 of 10 trials are done; the last step failed to edit paper.tex.</p>"
    script = [
        tool_call_body("task_context", {"task_id": task_id}, prompt_tokens=500),
        finish_body(answer, prompt_tokens=700),
    ]
    sea = ask_sea.AskSea()
    run = evaluate_sea([sea], "how many trials are done?", task_id)
    settings = run.settings
    assert settings["tool_profile"] == "none"
    assert isinstance(sea, WorkerSea)
    assert settings["use_memory"] is False
    assert run.prompt.endswith(ask_sea.ADD_TO_PROMPT.format(task_id=task_id))
    assert run.system_prompt_hook is not None and run.tools_hook is not None
    # ``/ask`` overrides neither LLM-call nor tool-call hook: both are identities.
    messages = [{"role": "user", "content": "hi"}]
    assert run.llm_call_hook is not None and run.llm_call_hook(messages) == messages
    assert run.tool_call_hook is not None and run.tool_call_hook("x", {}) == ALLOW
    with serve(script) as (url, requests):
        agent = ChatSorcarAgent("ask-sea-test")
        result = agent.run(
            prompt_template=run.prompt,
            model_name=MODEL,
            work_dir=str(tmp_path),
            max_steps=4,
            model_config={"base_url": url, "api_key": "local"},
            tool_profile=settings["tool_profile"],
            append_basic_tools=settings["tool_profile"] != "none",
            system_prompt_hook=run.system_prompt_hook,
            tools_hook=run.tools_hook,
            web_tools=settings["use_web_tools"],
            use_memory=settings["use_memory"],
            verbose=False,
        )
    parsed = yaml.safe_load(result)
    assert parsed["success"] is True
    assert parsed["summary"] == answer

    agentic = [r for r in requests if r.get("tools")]
    assert len(agentic) == 2, [list(r) for r in requests]
    for request in agentic:
        names = {t["function"]["name"] for t in request["tools"]}
        assert names == {"task_context", "finish"}
        system = str(next(m for m in request["messages"] if m["role"] == "system")["content"])
        assert system.startswith(sea.system_prompt("<the assembled prompt>"))
        assert "<the assembled prompt>" not in system
    user = next(m for m in agentic[0]["messages"] if m["role"] == "user")
    assert f"task with id {task_id}" in str(user["content"])
    tool_results = [m for m in agentic[1]["messages"] if m["role"] == "tool"]
    assert len(tool_results) == 1
    digest = str(tool_results[0]["content"])
    assert digest.startswith("== Task ==\n" + f"Task id: {task_id}")
    assert "== Transcript (13 entries, oldest first) ==" in digest
    assert "[11] RESULT (error): Edit failed" in digest
