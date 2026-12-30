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

import itertools
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from functools import partial
from pathlib import Path
from types import CodeType
from typing import Any

import pytest
import yaml

from kiss.agents.seas.ask import ask_sea
from kiss.agents.seas.base.base_sea import WorkerSea
from kiss.agents.sorcar import db_files, history_archive, task_digest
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
from kiss.tests.agents.sorcar.test_task_digest_sweep1026 import _collect
from kiss.tests.persistence_helpers import close_db, use_home
from kiss.tests.server.pause import LineStep, Pause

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
        line, doing = [ln for ln in task_digest.context(task_id).splitlines() if child in ln]
        assert line.startswith(f"[{child}] started "), line
        assert line.endswith(", running"), line
        assert doing.startswith(f"[{child}] running for ") and "steps=" not in doing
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
    assert f"[{running}] started " in past and ", running\n" in past
    assert f"[{ids[0]}] steps=9, cost=$0.90, started " in task_digest.context(parent)
    queried = [one for one in ids if any(f"'{one}'" in sql for sql in statements)]
    assert queried == [*listed, running]  # the running one for what it was doing


# Another process of the same history: it brings the chat of a task back from the archive.
_BRINGING_BACK = """
import sys

from kiss.agents.sorcar import history_archive

assert history_archive.ensure_live(task_id=sys.argv[1])
"""


def test_a_task_of_an_archived_chat_is_digested_where_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside ``where_task_is`` a task the daily pass archived is read from the archive.

    With its sub-task and the events of both; nothing is brought back for
    a digest.  Outside the block the readers see the live database alone.
    """
    from kiss.agents.sorcar import persistence

    use_home(monkeypatch, tmp_path / "home")
    then = int((time.time() - 45 * 86_400) * 1000)
    parent, other = (
        _persist(prompt, [{"type": "text_delta", "text": "Dispatching."}],
                 extra={"startTs": then, "endTs": then + 90_000}, result="done")
        for prompt in ("Old fan-out", "Old chat")
    )
    # The child's row grew after its end (a late charge): at 70 s it held what its event states.
    held = {"type": "usage_info", "text": "Steps: 5, Total tokens: 10,000, Budget: $0.5000, ",
            "total_steps": 5, "cost": "$0.5000", "ts": then + 30_000}
    child = _persist(
        "Old part", [held], result="done",
        extra={"subagent": {"parent_task_id": parent}, "startTs": then + 10_000,
               "endTs": then + 60_000, "steps": 9, "cost": 0.9},
    )
    with task_digest.where_task_is(parent):  # still live: the block changes nothing
        assert task_digest.load_task(parent) is not None
    db = persistence._get_db()
    db.execute("UPDATE task_history SET timestamp = ?", (then / 1000,))
    db.commit()
    assert history_archive.run().tasks == 3

    assert task_digest.load_task(parent) is None
    with task_digest.where_task_is(parent):
        task = task_digest.load_task(parent)
        assert task is not None and [ev["text"] for ev in task["events"]] == ["Dispatching."]
        assert [row["id"] for row in task_digest.child_tasks(parent)] == [child]
        past = task_digest.context(parent, as_of_ms=then + 70_000)
    assert f"[{child}] steps=5, cost=$0.50, started " in past
    with task_digest.where_task_is("no-such-task"):
        assert task_digest.load_task("no-such-task") is None
    assert db.execute("SELECT COUNT(*) FROM task_history").fetchone()[0] == 0
    # A task that another process brings back has left the archive with its events, whatever
    # a statement that is not read to its end holds of it for the thread's connection.
    with task_digest.where_task_is(other):
        kept = persistence._get_db().execute("SELECT id FROM task_history WHERE id = ?", (other,))
        subprocess.run(
            [sys.executable, "-c", _BRINGING_BACK, other], check=True, timeout=120,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        assert task_digest.load_task(other) is None
        kept.close()
    assert task_digest.load_task(other) is not None
    # An archive that cannot be read hides its tasks and takes nothing else down.
    (tmp_path / "home" / "history.old.db").write_bytes(b"not a database")
    with task_digest.where_task_is(parent):
        assert task_digest.load_task(parent) is None
    close_db()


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


def test_load_task_reads_the_row_and_its_events_in_one_snapshot() -> None:
    """A task another process deletes between the row's SELECT and the events' is read whole.

    Read apart, the row came back with no event: a task the history never held.  So it
    did in a transaction that the caller had begun on this thread's connection.
    """
    from kiss.agents.sorcar import persistence

    db = persistence._get_db()
    for begun in (False, True):
        task_id = _persist("Run the benchmark", [{"type": "text_delta", "text": "one"}])

        def delete_the_task(_entered: dict[str, Any]) -> bool:
            """Commit another process's delete of the task as the events' SELECT is to run."""
            with closing(db_files.connect(persistence._DB_PATH, isolation_level=None)) as other:
                other.execute("BEGIN IMMEDIATE")
                other.execute("DELETE FROM events WHERE task_id = ?", (task_id,))
                other.execute("DELETE FROM task_history WHERE id = ?", (task_id,))
                other.execute("COMMIT")
            return False

        if begun:
            db.execute("BEGIN")
        try:
            with Pause(persistence._select_event_rows.__code__, delete_the_task):
                task = task_digest.load_task(task_id)
        finally:
            if begun:
                db.execute("ROLLBACK")
        assert task is not None and [ev["text"] for ev in task["events"]] == ["one"]
        assert task_digest.load_task(task_id) is None

    # A transaction of this thread's connection is the caller's.  What it has not
    # committed is not in the history: the read neither sees it nor ends it.
    task_id = _persist("Run the benchmark", [{"type": "text_delta", "text": "two"}])
    db.execute("BEGIN")
    try:
        db.execute("UPDATE task_history SET task = 'during' WHERE id = ?", (task_id,))
        task = task_digest.load_task(task_id)
        assert db.in_transaction
        pending = db.execute("SELECT task FROM task_history WHERE id = ?", (task_id,)).fetchone()
    finally:
        db.execute("ROLLBACK")
    assert task is not None and (task["task"], pending[0]) == ("Run the benchmark", "during")
    assert [ev["text"] for ev in task["events"]] == ["two"]


# Another process of the same history.  For each task id on its input it flushes the
# task's last event and then saves its result, as the task's own process does when the
# task ends, and says ``ended``.
_ENDING_PEER = """
import sys

import kiss.agents.sorcar.persistence as th

for line in sys.stdin:
    task_id = line.strip()
    th._append_chat_event({"type": "text_delta", "text": "two"}, task_id=task_id)
    th._flush_chat_events(task_id)
    th._save_task_result("done", task_id, success=True)
    print("ended", flush=True)
"""


def _end(peer: subprocess.Popen[str], task_id: str) -> None:
    """Have the ending peer end task *task_id*, and wait until it has."""
    assert peer.stdin is not None and peer.stdout is not None
    peer.stdin.write(task_id + "\n")
    peer.stdin.flush()
    assert peer.stdout.readline() == "ended\n"


def _held(task: dict[str, Any] | None) -> tuple[str, ...]:
    """Return what a read found the history to hold of a task: its result, its events' texts."""
    assert task is not None
    return (task["result"], *(ev["text"] for ev in task["events"]))


def _read_as_the_task_ends(peer: subprocess.Popen[str], code: CodeType) -> set[tuple[str, ...]]:
    """Return what reads found of tasks that *peer* ended before each line of *code* in turn."""
    seen = set()
    for step in itertools.count():
        task_id = _persist("Run the benchmark", [{"type": "text_delta", "text": "one"}])
        hold = LineStep(step, code)
        tasks: list[dict[str, Any] | None] = []
        load = partial(_collect, partial(task_digest.load_task, task_id), tasks)
        reader = threading.Thread(target=hold.run, args=(load,))
        reader.start()
        assert hold.held.wait(60)
        _end(peer, task_id)
        hold.release()
        reader.join(60)
        assert not reader.is_alive()
        seen.add(_held(tasks[0]))
        if not hold.reached:  # the read ended first: every line was tried
            break
    return seen


def test_load_task_reads_both_files_of_the_history_in_one_snapshot() -> None:
    """A task another process ends while it is read comes back as the history held it.

    The row and the events are in two files, and a transaction sees each as of its
    first read of that file.  With the events' file read first, a task that ended before
    the row's file was read came back ``done`` without its last event.  The other
    process ends a task before each line of a read in turn, and of each look of a read
    at the versions of the files.  What this thread's connection read of the task
    before it ended and has not let go of, in a statement that is not read to its end
    or in a transaction, is not what the read returns.  A history that changes at
    every look ends the read: it does not go on for as long as the changes do.
    """
    from kiss.agents.sorcar import persistence

    # Ended before the read looked, or after: never the row of one and the events of the other.
    whole = {("done", "one", "two"), ("Agent Failed Abruptly", "one")}
    db = persistence._get_db()
    with subprocess.Popen(
        [sys.executable, "-c", _ENDING_PEER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    ) as peer:
        assert _read_as_the_task_ends(peer, task_digest.load_task.__code__) == whole
        assert _read_as_the_task_ends(peer, task_digest._file_versions.__code__) == whole
        for begun in (False, True):
            task_id = _persist("Run the benchmark", [{"type": "text_delta", "text": "one"}])
            if begun:
                db.execute("BEGIN")
            kept = db.execute("SELECT seq FROM events WHERE task_id = ?", (task_id,))
            try:
                if begun:
                    kept.fetchall()  # read to its end: the transaction keeps what it read
                _end(peer, task_id)
                task = task_digest.load_task(task_id)
            finally:
                kept.close()
                if begun:
                    db.execute("ROLLBACK")
            assert _held(task) == ("done", "one", "two")
        assert peer.stdin is not None
        peer.stdin.close()
    assert peer.returncode == 0

    task_id, elsewhere = (_persist("Run the benchmark", []) for _ in range(2))
    looks = itertools.count(1)
    with closing(db_files.connect(persistence._DB_PATH, isolation_level=None)) as other:

        def change_the_history(_entered: dict[str, Any]) -> bool:
            """Commit a change to another task as the read is to look at the versions."""
            other.execute(
                "UPDATE task_history SET steps = ? WHERE id = ?", (next(looks), elsewhere))
            return False

        with Pause(task_digest._file_versions.__code__, change_the_history):
            with pytest.raises(sqlite3.OperationalError, match="changed during each"):
                task_digest.load_task(task_id)
    assert next(looks) == 2 * task_digest._SNAPSHOT_ATTEMPTS + 1
    assert _held(task_digest.load_task(task_id)) == ("Agent Failed Abruptly",)


def test_messages_to_a_running_task_are_told_from_its_prompt_and_from_side_queries() -> None:
    """A message sent before the task printed its prompt is kept; only a real ``/ask`` is left out.

    The task's own prompt is the first one that is no message (``steer``).
    The agent read a message that only looks like ``/ask <question>``, and
    a question that waited in its queue (its echo is flagged ``read``, or a
    ``steer_settled`` names it: the task had no row yet).
    """
    task_id = _persist("Run the benchmark", [
        {"type": "prompt", "text": "correct it now", "steer": True},
        {"type": "prompt",
         "text": "## Previous tasks\nOLD CONTEXT MUST NOT APPEAR\n\nRun the benchmark"},
        {"type": "prompt", "text": "/askme anything", "steer": True},
        {"type": "prompt", "text": "  /ask after a space", "steer": True, "promptIds": "p9"},
        {"type": "prompt", "text": "/ask", "steer": True},
        {"type": "prompt", "text": "/ask typed before the row", "steer": True,
         "promptIds": [7, "p1"]},
        {"type": "steer_settled", "steer": True, "promptIds": ["p1"]},
        {"type": "prompt", "text": "/ask sent with no id", "steer": True, "read": True},
        {"type": "prompt", "text": "/ask a real question", "steer": True, "promptIds": ["p2"]},
        {"type": "ask_answer", "question": "a real question", "text": "42", "success": True},
    ])
    assert _entries(task_digest.transcript_page(task_id)) == [
        "[0] USER: correct it now",
        "[1] USER: /askme anything",
        "[2] USER: /ask after a space",
        "[3] USER: /ask",
        "[4] USER: /ask typed before the row",
        "[5] USER: /ask sent with no id",
        "[6] ASK ANSWER: Q: a real question",
    ]


def _summary_call(rounds: object, at: float) -> dict[str, Any]:
    """Return a persisted ``summary`` call that states *rounds* at *at* (epoch ms)."""
    return {"type": "tool_call", "name": "summary", "description": "recap", "ts": at,
            "extras": {"rounds_left": rounds}}


def test_context_states_the_rounds_the_newest_summary_plans() -> None:
    """The header carries the ``rounds_left`` of the newest summary that states a number.

    The printer stores the argument as a string in the event's
    ``extras``; a summary without it or with no whole number is passed
    over, a negative count reads as "unknown", and the context
    as of an instant before a summary shows the count stated before it.
    """
    now = int(time.time() * 1000)
    task_id = _persist("p", [
        {"type": "prompt", "text": "p", "ts": now - 800_000},
        _summary_call("3", now - 600_000),
        _summary_call("two", now - 400_000),
        _summary_call(" 1 ", now - 300_000),
        {"type": "tool_call", "name": "summary", "description": "no count", "ts": now - 200_000},
        {"type": "tool_call", "name": "Bash", "ts": now - 100_000, "extras": {"rounds_left": "9"}},
    ], extra={"startTs": now - 900_000})
    text = task_digest.context(task_id, max_chars=1, as_of_ms=now - 90_000)
    assert "older entries elided" in text and "recap" not in text
    when = task_digest._fmt_ts(now - 300_000)
    assert f"Rounds still planned: 1 (reported {when}, 3 min 30 s ago)" in text
    earlier = task_digest.context(task_id, as_of_ms=now - 350_000)
    assert "Rounds still planned: 3 (" in earlier
    assert "Rounds still planned" not in task_digest.context(
        task_id, as_of_ms=now - 650_000,
    )
    unsure = _persist("p", [_summary_call(2, now - 1000), _summary_call(-1, now)])
    assert "Rounds still planned: unknown (" in task_digest.context(unsure)
    undated = _persist("p", [_summary_call(0, float("inf"))])
    assert "Rounds still planned: 0 (reported unknown)" in task_digest.context(undated)


def _doing(text: str) -> list[str]:
    """Return the lines of the section on the running sub-agents of a context."""
    section = text.partition("== What the running sub-agents are doing (")[2]
    return section.partition("\n\n")[0].splitlines()


def test_context_shows_what_the_running_sub_agents_were_doing() -> None:
    """Each running one, and those it waits for: spend, silence, plan, summary, newest actions.

    A look at a task that waited for its sub-agents saw "steps=0, cost=$0.00" of each,
    however far it was.  Nothing dated after the instant asked about is told.
    """
    from kiss.agents.sorcar import persistence

    now = int(time.time() * 1000) - 1000
    parent = _persist("Fan out", [], extra={"startTs": now - 900_000})

    def child(prompt: str, of: str, events: list[dict[str, Any]], **columns: Any) -> str:
        extra = {"subagent": {"parent_task_id": of}, "startTs": now - 600_000} | columns
        return _persist(prompt, events, extra=extra)

    chunks = [{"type": "text_delta", "text": "x", "ts": now - 200_000}] * 40
    # The spend shown while parallel sub-agents run is not the task's own.
    shared = {"type": "usage_info", "text": "Tokens: 5, Budget: $10.50 (live)",
              "total_steps": 99, "cost": "$10.5000", "ts": now - 85_000}
    fixer = child("Fix the parser", parent, [
        _summary_call(4, now - 500_000),
        {"type": "usage_info", "text": "Steps: 33/100, ", "total_steps": 33, "cost": "$1.2500",
         "ts": now - 450_000},
        {"type": "tool_call", "name": "summary", "description": "Found the bug.\nFixing it.",
         "ts": now - 400_000, "extras": {"rounds_left": 2}},
        *[{"type": "tool_call", "name": "Read", "path": f"f{n}.py", "ts": now - 300_000}
          for n in range(30)],
        *chunks,
        shared,
        {"type": "tool_result", "content": "", "ts": now - 80_000},
        {"type": "tool_call", "name": "Bash", "command": "pytest -q", "ts": now - 70_000},
        {"type": "system_output", "text": "12 passed", "ts": now - 65_000},
        {"type": "tool_result", "content": "LATER", "ts": now - 10_000},
    ])
    helper = child("Check the grammar", fixer, [
        {"type": "tool_call", "name": "Bash", "command": "grep x", "ts": now - 100_000},
    ])
    silent = child("Not begun", parent, [])
    others = [
        child("Over", parent, [], endTs=now - 70_000),
        child("how far?", parent, [], subagent={"parent_task_id": parent, "side_channel": True}),
        child("Too late", parent, [], startTs=now - 5_000),
    ]
    db = persistence._get_db()
    late = f'{{"type": "LATER", "ts": {now - 63_000}, "ts": {now}}}'  # two dates
    strange = ['{torn', b'{"type": "blob"}', late, '{"type": "x", "name": "\\ud800"}']
    db.executemany(
        "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, ?, ?)",
        [(silent, 900 + n, row, now / 1000 - 61) for n, row in enumerate(strange)],
    )
    db.commit()
    when = task_digest._fmt_ts(now - 400_000)
    text = task_digest.context(parent, as_of_ms=now - 60_000)
    assert _doing(text) == [
        "2 of this task) ==",
        f"[{fixer}] running for 9 min 0 s, steps=33, cost=$1.25, last event 0 min 5 s ago (OUTPUT)",
        "    task: Fix the parser",
        f"    Rounds still planned: 2 (reported {when}, 5 min 40 s ago)",
        "    SUMMARY: Found the bug. Fixing it.",
        *[f'    TOOL CALL Read({{"path": "f{n}.py"}})' for n in (27, 28, 29)],
        '    TOOL CALL Bash({"command": "pytest -q"})',
        "    OUTPUT: 12 passed",
        "    waits for its own sub-agents:",
        f"    [{helper}] running for 9 min 0 s, last event 0 min 40 s ago (tool_call)",
        "        task: Check the grammar",
        '        TOOL CALL Bash({"command": "grep x"})',
        f"[{silent}] running for 9 min 0 s, last event 0 min 1 s ago (x)",
        "    task: Not begun",
    ]
    assert not any(one in "\n".join(_doing(text)) for one in others)
    assert "    RESULT: LATER" in _doing(task_digest.context(parent))
    assert _doing(task_digest.context(silent)) == []


def test_the_activity_of_a_large_fan_out_stays_within_its_room() -> None:
    """The newest running sub-agents share a fixed room; the others are counted."""
    now = int(time.time() * 1000)
    parent = _persist("Fan out", [])
    calls = [
        {"type": "tool_call", "name": "summary", "description": "s" * 3000, "ts": now},
        *[{"type": "tool_call", "name": "Bash", "command": str(n) * 900, "ts": now}
          for n in range(9)],
    ]
    ids = [
        _persist("Part " * 200, calls, extra={"subagent": {"parent_task_id": parent}})
        for _n in range(task_digest._ACTIVE_SHOWN + 3)
    ]
    _persist("Nested", [], extra={"subagent": {"parent_task_id": ids[-1]}})  # no room for it
    lines = _doing(task_digest.context(parent))
    assert lines[0] == f"{len(ids)} of this task) =="
    assert [ln[1:33] for ln in lines if ln.startswith("[")] == ids[3:]
    assert lines[-1] == "... 3 running sub-agents that started earlier omitted ..."
    assert sum("TOOL CALL" in ln and "8888" in ln for ln in lines) == len(ids) - 3
    assert len("\n".join(lines)) < 1.5 * task_digest._ACTIVE_CHARS


def test_only_the_tasks_own_complete_declarations_update_its_plan() -> None:
    """A plan may precede the first summary, or change between summaries."""
    at = int(time.time() * 1000) - 10_000
    task_id = _persist("p", [
        {"type": "text_delta", "text": "Rounds left: 1", "ts": at},
        {"type": "text_delta", "text": "2.\nStarting now.", "ts": at + 1},
        {"type": "thinking_delta", "text": "Rounds left: 8.", "ts": at + 2},
        {"type": "prompt", "text": "Rounds left: 9.", "ts": at + 3},
        {"type": "tool_result", "content": "Rounds left: 5.", "ts": at + 4},
        {"type": "text_delta", "text": "Example:\nRounds left: 6.", "ts": at + 5},
        _summary_call(3, at + 6),
        {"type": "tool_call", "name": "Bash", "ts": at + 7,
         "description": "Rounds left: 2. Run checks", "command": "echo done"},
        {"type": "tool_call", "name": "Bash", "ts": at + 8,
         "description": "Examine the log", "command": "Rounds left: 42."},
        {"type": "text_delta", "text": "Rounds left: 0.", "ts": at + 9},
    ])
    assert "Rounds still planned" not in task_digest.context(task_id, as_of_ms=at)
    assert "Rounds still planned: 12 (" in task_digest.context(task_id, as_of_ms=at + 5)
    assert "Rounds still planned: 3 (" in task_digest.context(task_id, as_of_ms=at + 6)
    assert "Rounds still planned: 2 (" in task_digest.context(task_id, as_of_ms=at + 8)
    assert "Rounds still planned: 0 (" in task_digest.context(task_id)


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
        f"[{running_worker}] started {created}, running\n"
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

    # Nothing is elided when everything fits, also when the first entry is
    # shorter than the marker that would stand for it.  A past instant fixes
    # the header's clock.
    short = _persist("p", [{"type": "tool_result", "content": c} for c in ("A", "y" * 300, "z")])
    as_of = int(time.time() * 1000)
    time.sleep(0.002)
    whole = task_digest.context(short, max_chars=10**9, as_of_ms=as_of)
    assert whole.endswith("\n[0] RESULT: A\n[1] RESULT: " + "y" * 300 + "\n[2] RESULT: z")
    assert task_digest.context(short, max_chars=len(whole), as_of_ms=as_of) == whole
    assert task_digest.context(short, max_chars=len(whole) - 1, as_of_ms=as_of).endswith(
        "\n[... 2 older entries elided ...]\n[2] RESULT: z"
    )

    # The newest entry is kept whole even when it alone overflows the budget.
    tight = task_digest.context(task_id, max_chars=10)
    assert tight.endswith(
        "[... 399 older entries elided ...]\n[399] RESULT: result 399\n" + "y" * 300
    )
    lone = _persist("p", [{"type": "tool_result", "content": "A"}])
    assert task_digest.context(lone, max_chars=10).endswith("first) ==\n[0] RESULT: A")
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
