# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end runs of projects/speed-audit-2026-09-19 on a small history.

The fixture is a ``history.db`` with the daemon's own schema
(``persistence._init_tables``), whose JSON events are in the
``events.db`` beside it; the README.md extraction SQL runs on copies of
the two unchanged except for its ``/tmp/`` paths, and both scripts then
run as real subprocesses in a private directory.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from kiss.agents.sorcar.persistence import _init_tables
from kiss.tests.conftest import IS_WINDOWS

SCRIPTS = Path(__file__).resolve().parents[4] / "projects" / "speed-audit-2026-09-19"
T0 = int(time.time()) - 3600  # inside the README's 7-day window
CMD = "echo café " + "x" * 800  # longer than any 600-character event snippet


def _event(kind: str, **fields: object) -> dict[str, object]:
    """Return one event as the daemon stores it."""
    return {"type": kind, **fields}


def _usage(steps: int, context: bool = True) -> dict[str, object]:
    """Return a usage_info step marker, with or without its Context figure."""
    text = f"Steps: {steps}/10" + (", Context: 1,000/9" if context else "")
    return _event("usage_info", text=text, model="mB" if steps > 1 else "mA")


def _call(name: str, **fields: object) -> dict[str, object]:
    return _event("tool_call", name=name, **fields)


def _result(name: str) -> dict[str, object]:
    return _event("tool_result", tool_name=name, is_error=False, content="ok")


# (seconds after T0, event) of the top-level task A.
EVENTS_A = [
    (0, _event("task_settings")),
    (1, _event("prompt", text="do it", steer=False)),
    (5, _usage(1)),
    (5, _call("Bash", command=CMD)),
    (7, _result("Bash")),
    (8, _event("prompt", text="also this", steer=True)),
    (10, _usage(2, context=False)),
    (10, _call("Read", path="/repo/SORCAR.md")),
    (11, _result("Read")),
    (12, _event("result", success=False, is_continue=True)),
    (20, _usage(3)),
    (20, _call("Read", path="/repo/NOT_SORCAR.md", description="see SORCAR.md")),
    (20, _call("memory_search", query="SORCAR.md")),
    (21, _result("Read")),
    (21, _result("memory_search")),
    (25, _usage(4, context=False)),
    (25, _call("memory_search", query="x")),
    (25, _call("Read", path="/repo/sorcar.md")),
    (26, _result("memory_search")),
    (26, _result("Read")),
    (30, _usage(5)),
    (30, _call("summary", description="did things")),
    (31, _result("summary")),
    (40, _usage(6)),
    (40, _call("run_parallel", tasks="[]")),  # abandoned: the step ends without a result
    (100, _usage(7)),
    (100, _call("Bash", command=CMD)),
    (100, _call("Bash", command=CMD + " y")),
    (102, _result("Bash")),
    (103, _result("Bash")),
    (110, _usage(8)),
    (110, _call("run_parallel", tasks="[]")),
    (250, _result("run_parallel")),
    (255, _usage(9)),
    (255, _call("Write", path="/repo/out.txt")),  # interrupted: no result
    (260, _event("result", success=True, is_continue=False)),
]
# The sub-agent B starts 80 s into the completed run_parallel call.
EVENTS_B = [
    (190, _event("prompt", text="review x", steer=False)),
    (200, _usage(1)),
    (200, _call("Read", path="/repo/NOT_SORCAR.md", description="see SORCAR.md")),
    (201, _result("Read")),
    (240, _event("result", success=True, is_continue=False)),
]


def _build_history(path: Path) -> None:
    """Write tasks A and B into a fresh history.db, and their events into its events.db."""
    con = sqlite3.connect(path)
    _init_tables(con)
    for tid, parent, start, end in (("A", "", 0, 260), ("B", "A", 190, 240)):
        con.execute(
            "insert into task_history (id, timestamp, task, chat_id, model, cost, steps,"
            " start_ts, end_ts, parent_task_id, max_budget) values (?,?,?,?,?,?,?,?,?,?,?)",
            (tid, T0 + start, "do it" if tid == "A" else "review x", "c1", "mA", 1.0, 9,
             T0 + start, T0 + end, parent, 5.0),
        )
    for tid, events in (("A", EVENTS_A), ("B", EVENTS_B)):
        con.executemany(
            "insert into events (task_id, seq, event_json, timestamp) values (?,?,?,?)",
            [(tid, seq, json.dumps(ev), T0 + dt) for seq, (dt, ev) in enumerate(events, 1)],
        )
    con.commit()
    con.close()


def _extract(work: Path) -> None:
    """Run the README.md extraction on a history.db built in *work*."""
    readme = (SCRIPTS / "README.md").read_text()
    match = re.search(r'sqlite3 /tmp/speed7\.db "\n(.*?)"\n', readme, re.S)
    assert match is not None
    _build_history(work / "history.db")
    for name, copy in (("history.db", "speed7.db"), ("events.db", "speed7e.db")):
        src = sqlite3.connect(work / name)
        src.execute(f"VACUUM INTO '{work}/{copy}'")
        src.close()
    con = sqlite3.connect(work / "speed7.db")
    con.executescript(match.group(1).replace("/tmp/", f"{work}/"))
    con.close()


def _script(work: Path, name: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / name), str(work)],
        capture_output=True, text=True, timeout=120,
    )


def _run(work: Path) -> str:
    for name in ("speed_analysis.py", "speed_report.py"):
        proc = _script(work, name)
        assert proc.returncode == 0, proc.stderr
    return (work / "speed7_report.txt").read_text()


def test_report_from_the_documented_extraction(tmp_path: Path) -> None:
    _extract(tmp_path)
    report = _run(tmp_path)
    a = sqlite3.connect(tmp_path / "speed7a.db")
    steps = a.execute(
        "select step_no, llm_time, tool_time, ntools, tools, model, ctx from steps"
        " where task_id='A' order by step_no"
    ).fetchall()
    # The steer prompt joins the running step; issued tool names survive a missing result.
    assert steps[:3] == [(1, 4.0, 2.0, 1, "Bash", "mA", 1000),
                         (2, 3.0, 1.0, 1, "Read", "mB", None),
                         (3, 9.0, 1.0, 2, "Read,memory_search", "mB", 1000)]
    assert steps[5] == (6, 9.0, None, 1, "run_parallel", "mB", 1000)
    assert steps[8] == (9, 5.0, None, 1, "Write", "mB", 1000)
    # The full command is stored; only the true repeat counts.
    cmds = [r[0] for r in a.execute("select cmd from calls where tool='Bash' order by ts")]
    assert cmds == [CMD, CMD, CMD + " y"]
    assert "identical command re-run inside same task: 1 distinct cmds, 1 repeat executions" in (
        report
    )
    # The completed run_parallel keeps its own start; its window holds B.
    assert a.execute("select ts, dur from calls where tool='run_parallel'").fetchall() == [
        (T0 + 110, 140.0)
    ]
    assert "  calls 1  parent wait 0.0 h" in report
    assert "single-child batches 1 (0.0 h)" in report
    assert "## B. Outcomes (top-level): {'success': 1}" in report
    assert "tasks with an is_continue=true finish: 1" in report
    assert "tasks with >1 non-steer prompt event (restart): 0" in report
    # Of the two solo Read steps only A's /repo/SORCAR.md counts, not B's NOT_SORCAR.md
    # whose call also mentions SORCAR.md; nor sorcar.md or a memory_search query.
    assert "single Read step                          2 steps" in report
    assert "Read SORCAR.md alone (any step)           1 steps" in report
    # Steps 2-4 are read-only, whatever the order of the tools inside a step.
    assert "consecutive read-only steps (could be batched) 2 steps" in report
    assert "summary calls 1 over 10 steps = one per 10.0 steps" in report
    assert re.search(r"\n  mB +steps +8 ", report)


def test_rebuild_is_atomic_for_readers_and_an_aborted_one_keeps_the_old(
    tmp_path: Path,
) -> None:
    _extract(tmp_path)
    # 100 copies of task A: a rebuild outside one transaction commits ~2000 times.
    d = sqlite3.connect(tmp_path / "speed7d.db")
    th_a = d.execute("select * from th where id='A'").fetchone()
    ev_a = d.execute("select * from ev where task_id='A'").fetchall()
    for i in range(100):
        d.execute(f"insert into th values ({','.join('?' * len(th_a))})", (f"A{i}", *th_a[1:]))
        d.executemany(f"insert into ev values ({','.join('?' * len(ev_a[0]))})",
                      [(f"A{i}", *row[1:]) for row in ev_a])
    d.commit()
    d.close()
    _run(tmp_path)
    path = tmp_path / "speed7a.db"
    counts = "select (select count(*) from steps), (select count(*) from calls),"
    counts += " (select count(*) from tasks)"
    expected = sqlite3.connect(path).execute(counts).fetchone()
    seen: set[object] = set()
    done = threading.Event()
    reader = threading.Thread(target=_read_until, args=(path, counts, done, seen))
    reader.start()
    try:
        for _ in range(4):
            proc = _script(tmp_path, "speed_analysis.py")
            assert proc.returncode == 0, proc.stderr
    finally:
        done.set()
        reader.join()
    assert seen == {expected}
    # A rebuild that cannot take the write lock fails and leaves the tables whole.
    blocker = sqlite3.connect(path, isolation_level=None)
    blocker.execute("begin immediate")
    try:
        proc = _script(tmp_path, "speed_analysis.py")
    finally:
        blocker.execute("rollback")
        blocker.close()
    assert proc.returncode != 0 and "database is locked" in proc.stderr
    assert sqlite3.connect(path).execute(counts).fetchone() == expected


def _read_until(
    path: Path, query: str, done: threading.Event, seen: set[object]
) -> None:
    """Record what *query* returns (or its error) in read transactions until *done* is set."""
    con = sqlite3.connect(path, isolation_level=None, timeout=30)
    while not done.is_set():
        con.execute("begin")
        try:
            seen.add(con.execute(query).fetchone())
        except sqlite3.OperationalError as exc:  # a table dropped and not yet re-created
            seen.add(str(exc))
        con.execute("commit")
    con.close()


def test_report_is_replaced_not_rewritten_and_uses_the_step_index(tmp_path: Path) -> None:
    _extract(tmp_path)
    first = _run(tmp_path)
    with contextlib.ExitStack() as readers:
        # Windows replaces no file that a program holds open (``os.replace``: WinError 5), so
        # only a POSIX reader can hold the old report over the second run.
        old = None if IS_WINDOWS else readers.enter_context(open(tmp_path / "speed7_report.txt"))
        d = sqlite3.connect(tmp_path / "speed7d.db")
        d.execute("delete from ev where task_id='B'")
        d.execute("delete from th where id='B'")
        d.execute("delete from ev where 'summary' in (name, tool_name)")
        d.commit()
        d.close()
        second = _run(tmp_path)
        assert old is None or old.read() == first  # an open reader keeps the complete old report
    assert second != first and "Tasks 1  top-level 1  sub-agents 0" in second
    assert "summary calls 0 over 9 steps = one per n/a" in second
    a = sqlite3.connect(tmp_path / "speed7a.db")
    assert [r[2] for r in a.execute("pragma index_info('calls_task_step')")] == [
        "task_id", "step_no",
    ]
    plan = a.execute(
        "explain query plan select 1 from steps where exists (select 1 from calls c"
        " where c.task_id=steps.task_id and c.step_no=steps.step_no)"
    ).fetchall()
    assert any("calls_task_step" in row[3] for row in plan), plan


def test_empty_window_writes_a_no_data_report(tmp_path: Path) -> None:
    con = sqlite3.connect(tmp_path / "speed7d.db")
    con.execute("create table th(id, parent_task_id, model, cost, task, max_budget,"
                " start_ts, end_ts)")
    con.execute("create table ev(task_id, seq, ts, type, name, tool_name, is_error,"
                " text_len, content_len, model, command, path, steer, snippet)")
    con.close()
    assert _run(tmp_path).endswith("no tasks in the window")
