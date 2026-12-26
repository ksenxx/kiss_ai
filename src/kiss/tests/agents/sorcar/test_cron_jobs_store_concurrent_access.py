# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The cron job store: the ``cron`` table of ``$KISS_HOME/history.db``.

The jobs were one JSON file, ``$KISS_HOME/cron/jobs.json``, replaced
whole on every save.  They are now rows of the history database, and
these tests hold the table to what the file gave: readers and writers
of several threads and several processes never lose a job or an update,
each home has its own jobs, and the database is its owner's alone once
it holds a job.  The file an earlier release left is imported once,
whole, however many processes start together, and is kept beside its
old place; an import that cannot finish changes nothing a later one
does not complete.  ``adopt_previous_home_jobs`` reads the store of
another home whichever of the two it is still in.

End to end: real SQLite files under ``tmp_path``, real ``kiss-cron``
processes, no test doubles.  ``monkeypatch`` sets the environment and
the path of the history database only (``use_home``).

Branches of the store these tests cannot reach: the Windows-only waits
of ``replace_waiting_for_readers`` (the job file is moved aside while a
reader has it open) run on Windows alone.
"""

from __future__ import annotations

import contextlib
import json
import re
import shlex
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar import cron_agent, persistence
from kiss.agents.sorcar.cron_agent import cron_job, load_jobs, save_jobs
from kiss.tests.agents.sorcar.test_cron_agent import (
    _isolated_kiss_home,  # noqa: F401
    _stored_jobs,
)
from kiss.tests.conftest import (
    HOT_READER_PAUSE,
    IS_WINDOWS,
    is_root,
    source_pinned_env,
    wait_for,
)
from kiss.tests.persistence_helpers import close_db, use_home

_WRITERS = 4
_ROUNDS = 60

# ``kiss-cron`` with the arguments after the first, started once the file
# named by the first exists: the processes of a test are all loaded and
# waiting when they are let go, so they reach the store together.
_GATED_CLI = """
import os, sys, time
from pathlib import Path
from kiss.agents.sorcar import cron_agent
gate = Path(sys.argv.pop(1))
(gate.parent / f"ready-{os.getpid()}").touch()
deadline = time.monotonic() + 120
while not gate.exists():
    if time.monotonic() > deadline:
        sys.exit("the gate never opened")
    time.sleep(0.001)
cron_agent.main()
"""

# A process that creates ``count`` jobs named ``<tag>-<n>`` and pauses each:
# two read-modify-write passes over the store per job.
_GATED_WRITER = """
import os, sys, time
from pathlib import Path
import yaml
from kiss.agents.sorcar.cron_agent import apply_job_action, cron_job
gate, tag, count = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
(gate.parent / f"ready-{os.getpid()}").touch()
deadline = time.monotonic() + 120
while not gate.exists():
    if time.monotonic() > deadline:
        sys.exit("the gate never opened")
    time.sleep(0.001)
for n in range(count):
    created = yaml.safe_load(cron_job(
        "create", name=f"{tag}-{n}", command=f"echo {tag} {n}", schedule="every 1h",
    ))["created"]
    assert apply_job_action("pause", created["id"]) == ""
"""

# A listing that stops between its read of the job file and its read of
# the table: it creates the file named first once it is there and goes on
# once the file named second exists.  The trace function only watches
# the calls of the process; the store's functions run as they are.
_PAUSED_READER = """
import json, sys, time
from pathlib import Path
from kiss.agents.sorcar import cron_agent
parked, go = Path(sys.argv[1]), Path(sys.argv[2])
def pause_at_the_table(frame, event, arg):
    if frame.f_code is cron_agent._table_jobs.__code__:
        parked.touch()
        deadline = time.monotonic() + 120
        while not go.exists():
            if time.monotonic() > deadline:
                sys.exit("never let go")
            time.sleep(0.001)
sys.settrace(pause_at_the_table)
jobs = cron_agent.load_jobs()
sys.settrace(None)
print(json.dumps([job["name"] for job in jobs]))
"""


def _start(home: Path, gate: Path, code: str, *args: str) -> subprocess.Popen[str]:
    """Start *code* with *args* on the KISS home *home*; it goes on once *gate* exists."""
    return subprocess.Popen(
        [sys.executable, "-c", code, str(gate), *args],
        env=source_pinned_env(KISS_HOME=str(home)),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def _reap(processes: list[subprocess.Popen[str]]) -> None:
    """Kill each of *processes* still running, wait for it and close its pipes."""
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=30)
        for pipe in (process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()


def _release_together(gate: Path, starts: list[tuple[Path, str, list[str]]]) -> list[str]:
    """Start a process per ``(home, code, args)`` of *starts*, let them go at once.

    Returns what each printed.  Whatever fails on the way, a failed start
    included, no process started is left waiting or running.
    """
    processes: list[subprocess.Popen[str]] = []
    try:
        for home, code, args in starts:
            processes.append(_start(home, gate, code, *args))
        deadline = time.monotonic() + 120
        while len(list(gate.parent.glob("ready-*"))) < len(processes):
            exited = [process for process in processes if process.poll() is not None]
            assert not exited, f"a process ended before it was ready: {exited[0].communicate()}"
            assert time.monotonic() < deadline, "the processes did not start"
            time.sleep(0.01)
        gate.touch()
        printed = []
        for process in processes:
            stdout, stderr = process.communicate(timeout=120)
            assert process.returncode == 0, stderr
            printed.append(stdout)
        return printed
    finally:
        gate.touch()
        _reap(processes)


def _leave_job_file(home: Path, entries: list[Any]) -> Path:
    """Write *entries* to ``cron/jobs.json`` of *home* the way a release before the table did."""
    store = home / "cron" / "jobs.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    store.chmod(0o600)
    return store


def _job_files(home: Path) -> list[str]:
    """The names under ``cron/`` of *home* that are the job file or a kept copy of it."""
    return sorted(p.name for p in (home / "cron").glob("jobs.json*"))


def _insert_rows(home: Path, rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Add *rows* (id, job) to the ``cron`` table of *home* by hand; return the table's rows."""
    with contextlib.closing(sqlite3.connect(home / "history.db")) as db:
        with db:
            db.executemany("INSERT INTO cron (id, job) VALUES (?, ?)", rows)
        return db.execute("SELECT id, job FROM cron ORDER BY rowid").fetchall()


def _records(*names: str) -> list[dict[str, Any]]:
    """Job records as the scheduler stores them: created in this test's home, then taken out."""
    for name in names:
        cron_job("create", name=name, command=f"echo {name}", schedule="every 1h")
    records = load_jobs()
    save_jobs([])
    return records


def _writer(tag: int, stop: threading.Event, errors: list[str]) -> None:
    try:
        for i in range(_ROUNDS):
            if stop.is_set():  # the test is over: it failed
                return
            save_jobs([{"id": f"job-{tag}", "last_summary": f"round {i}", "pad": "x" * 2000}])
    except Exception as exc:  # noqa: BLE001 - any failure of a writer fails the test
        errors.append(f"writer {tag}: {exc!r}")


def _reader(
    stop: threading.Event, reads: list[int], empties: list[int], errors: list[str],
) -> None:
    try:
        while not stop.is_set():
            time.sleep(HOT_READER_PAUSE)
            jobs = load_jobs()
            reads[0] += 1
            if not jobs:
                empties[0] += 1
    except Exception as exc:  # noqa: BLE001 - any failure of the reader fails the test
        errors.append(f"reader: {exc!r}")


@pytest.mark.timeout(120)
def test_concurrent_save_and_load_never_fail_or_read_empty(tmp_path: Path) -> None:
    """Writers never raise and a hot reader never sees a store between two saves."""
    save_jobs([{"id": "seed"}])
    stop = threading.Event()
    errors: list[str] = []
    empties = [0]
    reads = [0]
    reader = threading.Thread(target=_reader, args=(stop, reads, empties, errors), daemon=True)
    writers = [
        threading.Thread(target=_writer, args=(i, stop, errors), daemon=True)
        for i in range(_WRITERS)
    ]
    reader.start()
    deadline = time.monotonic() + 90
    try:
        # The reader is reading before the writers start, and while they write.
        assert wait_for(lambda: reads[0] > 0 or bool(errors)), "reader never ran"
        for t in writers:
            t.start()
        for t in writers:
            t.join(max(0.0, deadline - time.monotonic()))
    finally:
        # A failed start too: the writers started stop after their round, and every
        # worker is joined before the test's home goes.
        stop.set()
        for t in [reader, *writers]:
            if t.ident is not None:
                t.join(max(10.0, deadline - time.monotonic()))

    assert not any(t.is_alive() for t in [reader, *writers]), "a worker never ended"
    assert errors == []
    assert empties[0] == 0, f"{empties[0]} of {reads[0]} reads saw an empty store"
    assert load_jobs()[0]["id"].startswith("job-")
    # A save writes the database (its two files) and nothing else: no job file, no staging file.
    database = ("history.db", "events.db")
    assert [p.name for p in tmp_path.iterdir() if not p.name.startswith(database)] == []


@pytest.mark.timeout(300)
def test_concurrent_processes_lose_no_update_and_each_home_has_its_own_jobs(
    tmp_path: Path,
) -> None:
    """Every create and every pause of eight processes on two homes is in its home's table."""
    gate = tmp_path / "gate" / "go"
    gate.parent.mkdir()
    kiss, brand = tmp_path / ".kiss", tmp_path / ".s10s"
    writers = [(kiss, f"k{n}") for n in range(6)] + [(brand, f"b{n}") for n in range(2)]
    _release_together(gate, [(home, _GATED_WRITER, [tag, "10"]) for home, tag in writers])
    for home in (kiss, brand):
        stored = _stored_jobs(home)
        assert sorted(job["name"] for job in stored) == sorted(
            f"{tag}-{n}" for writer_home, tag in writers if writer_home == home for n in range(10)
        )
        assert not any(job["enabled"] for job in stored), "a pause was overwritten"
        assert len({job["id"] for job in stored}) == len(stored)
        assert _job_files(home) == []


def test_job_file_of_an_earlier_release_is_imported_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first change of the store moves ``cron/jobs.json`` into the table, whole and once.

    The home is one an earlier release ran from: its job file, and its
    ``history.db`` without the ``cron`` table, which the database gets
    when this release opens it.
    """
    first, second = _records("first", "second")
    # A key no release wrote (a hand edit, a later release's), a second job
    # under one id (listed under an id of its own, so that it can be run,
    # paused and removed) and the order of the list all travel; entries
    # that are no jobs were never listed and stay in the kept file.
    twin = {**second, "name": "twin", "notes": {"tags": ["a", "ü"], "depth": {"n": 1.5}}}
    home = tmp_path / "upgraded"
    store = _leave_job_file(home, [first, second, twin, "no job", {"name": "no id"}])
    twin = {**twin, "id": f"{second['id']}-2"}
    original = store.read_bytes()
    use_home(monkeypatch, home)
    persistence._get_db()
    close_db()
    with contextlib.closing(sqlite3.connect(home / "history.db")) as db:
        db.execute("DROP TABLE cron")
    # A reader ahead of the first change lists the file's jobs; nothing moves.
    assert load_jobs() == [first, second, twin]
    assert yaml.safe_load(cron_job("list"))["jobs"][2]["name"] == "twin"
    assert store.read_bytes() == original and _stored_jobs(home) == []

    assert cron_agent.apply_job_action("pause", first["id"]) == ""
    assert _stored_jobs(home) == [{**first, "enabled": False}, second, twin]
    assert load_jobs() == _stored_jobs(home)
    (kept,) = _job_files(home)
    assert re.fullmatch(r"jobs\.json\.imported-\d{8}T\d{6}\.\d{6}Z", kept)
    assert (home / "cron" / kept).read_bytes() == original
    if not IS_WINDOWS:  # Windows has no POSIX mode bits
        # The jobs are as private in the database as they were in the file.
        database = [home / f"history.db{suffix}" for suffix in ("", "-wal", "-shm")]
        assert all(p.is_file() for p in database)
        for private in (home / "cron" / kept, *database):
            assert stat.S_IMODE(private.stat().st_mode) == 0o600, private

    # Never again: a job removed stays removed (it alone: the second job that
    # was under its id stays) and the kept file is not read.
    assert cron_agent.apply_job_action("remove", second["id"]) == ""
    assert [job["name"] for job in load_jobs()] == ["first", "twin"]
    assert [job["name"] for job in _stored_jobs(home)] == ["first", "twin"]
    assert _job_files(home) == [kept] and (home / "cron" / kept).read_bytes() == original


@pytest.mark.timeout(300)
def test_processes_starting_together_import_the_job_file_once(tmp_path: Path) -> None:
    """Ticks, creates and listings racing for an upgraded home: no job lost, doubled or run twice.

    The daemon's scheduler, ``kiss-cron --tick`` and a cron session all
    find the job file of the earlier release on their first start after
    the upgrade.  Whichever takes the store lock first imports it; the
    others find the jobs in the table.  The job that is due runs once.
    """
    ran = tmp_path / "ran.txt"
    records = _records("due", "daily", "paused", "weekly")
    # The path quoted, with forward slashes: Git bash, the command's shell on Windows,
    # takes the backslashes of a bare Windows path as escapes.
    records[0] = {
        **records[0], "command": f"echo ran >> {shlex.quote(ran.as_posix())} && echo done",
        "schedule": "1h", "one_shot": True, "next_run_at": time.time() - 1,
    }
    records[2] = {**records[2], "enabled": False, "next_run_at": None}
    home = tmp_path / "upgraded"
    store = _leave_job_file(home, records)
    original = store.read_bytes()
    gate = tmp_path / "gate" / "go"
    gate.parent.mkdir()
    commands = [
        *(["--tick"] for _ in range(3)),
        *(["--create", f"new{n}", "--schedule", "every 1h", "--command", f"echo {n}"]
          for n in range(4)),
        *(["--list"] for _ in range(3)),
    ]
    printed = _release_together(gate, [(home, _GATED_CLI, command) for command in commands])
    # A tick that found another process at the store skipped its pass, as
    # an overlapping tick does: the scheduler's next pass runs what is
    # still due then.
    subprocess.run(
        [sys.executable, "-m", "kiss.agents.sorcar.cron_agent", "--tick"],
        env=source_pinned_env(KISS_HOME=str(home)), check=True, capture_output=True, timeout=120,
    )

    stored = _stored_jobs(home)
    # The file's jobs once each, in the file's order, ahead of the new ones;
    # those no process had a reason to touch are the records of the file.
    assert [job["id"] for job in stored[:4]] == [job["id"] for job in records]
    assert stored[1:4] == records[1:]
    assert sorted(job["name"] for job in stored[4:]) == [f"new{n}" for n in range(4)]
    # A listing saw every job of the file once, whichever store it was in.
    for listing in printed[-3:]:
        listed = [job["id"] for job in yaml.safe_load(listing)["jobs"]]
        assert len(set(listed)) == len(listed)
        assert {job["id"] for job in records} <= set(listed)
    assert ran.read_text(encoding="utf-8").split() == ["ran"]
    assert stored[0]["enabled"] is False and stored[0]["last_status"] == "ok"
    (kept,) = _job_files(home)
    assert kept.startswith("jobs.json.imported-")
    assert (home / "cron" / kept).read_bytes() == original


def test_an_import_that_cannot_finish_is_completed_by_a_later_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither half of an import loses or doubles a job when the other half fails.

    The rows are committed first and the file is moved aside second.  A
    database that cannot be written leaves the file as the store; a file
    that cannot be moved (as after a crash between the two steps) leaves
    its jobs in both places, where readers count them once and the next
    change only has the file left to move.  The change that ran into
    either is refused.
    """
    records = _records("first", "second")
    # Two jobs under one id (a hand edit) are counted once each, too.
    records.append({**records[1], "name": "twin"})
    home = tmp_path / "upgraded"
    store = _leave_job_file(home, records)
    filed = list(records)  # the rows of the import: under the file's ids until the first save
    records[2] = {**records[2], "id": f"{records[1]['id']}-2"}  # as every reader lists it
    original = store.read_bytes()
    use_home(monkeypatch, home)
    job_id = records[0]["id"]
    db = persistence._get_db()
    # The database refuses writes on this connection (SQLite's own switch):
    # nothing is imported, the file stays.
    db.execute("PRAGMA query_only = ON")
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            cron_agent.apply_job_action("pause", job_id)
    finally:
        db.execute("PRAGMA query_only = OFF")
    assert store.read_bytes() == original and _stored_jobs(home) == []
    assert load_jobs() == records
    # chmod cannot make a directory unwritable on Windows, nor to root.
    if not IS_WINDOWS and not is_root():
        (home / "cron").chmod(0o500)
        try:
            with pytest.raises(PermissionError):
                cron_agent.apply_job_action("pause", job_id)
            assert store.read_bytes() == original and _stored_jobs(home) == filed
            assert load_jobs() == records
        finally:
            (home / "cron").chmod(0o700)
    assert cron_agent.apply_job_action("pause", job_id) == ""
    assert _stored_jobs(home) == [{**records[0], "enabled": False}, *records[1:]]
    (kept,) = _job_files(home)
    assert (home / "cron" / kept).read_bytes() == original


def test_a_job_file_beside_a_table_with_jobs_adds_the_jobs_the_table_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job file found beside a table that has jobs adds every job the table has no row for.

    A file put back after the import, by hand or by an older release.
    A row of the table stands for the file's first job of its id, so the
    table's record of a job wins over the file's; a second job under
    that id (a hand edit) is one the table lacks, like a job of another
    id, and is listed under an id of its own that no job of the table
    has.  Named apart in the file alone it took ``<id>-2``, the id of
    another job of the table here, counted as imported and was lost.  A
    reader ahead of the import and the import agree, and so does a reader
    of an import that committed and could not move the file.
    """
    first, other, named = _records("first", "other", "named")
    twin = {**first, "name": "twin", "command": "echo twin"}
    named = {**named, "id": f"{first['id']}-2"}
    home = tmp_path / "put back"
    use_home(monkeypatch, home)
    save_jobs([{**first, "enabled": False}, named])
    assert "no job" in cron_agent.apply_job_action("pause", "none")  # leaves the lock's file
    _leave_job_file(home, [first, twin, other])
    twin = {**twin, "id": f"{first['id']}-3"}
    assert load_jobs() == [{**first, "enabled": False}, named, twin, other]
    # chmod cannot make a directory unwritable on Windows, nor to root.
    if not IS_WINDOWS and not is_root():
        (home / "cron").chmod(0o500)
        try:
            with pytest.raises(PermissionError):
                cron_agent.apply_job_action("pause", other["id"])
            assert len(_stored_jobs(home)) == 4 and _job_files(home) == ["jobs.json"]
            assert load_jobs() == [{**first, "enabled": False}, named, twin, other]
        finally:
            (home / "cron").chmod(0o700)
    assert cron_agent.apply_job_action("pause", other["id"]) == ""
    merged = [{**first, "enabled": False}, named, twin, {**other, "enabled": False}]
    assert _stored_jobs(home) == merged and load_jobs() == merged
    (kept,) = _job_files(home)
    assert kept.startswith("jobs.json.imported-")


def test_a_stored_id_that_is_no_text_stands_for_no_job_of_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The table's job ``7``, a number and so malformed, is not the job file's job ``"7"``.

    The table's index column holds both ids as the text ``7``.  Counted
    by it, the row of the malformed job stood for the file's valid one:
    the reader ahead of the import did not list it, the import stored no
    row for it and moved the file away, and the tick disabled the only
    job left, so the valid job never ran.  An import that committed and
    could not move the file still adds nothing twice.  Beside a table
    with a row that is no JSON the file is kept, not imported.
    """
    bad, good = _records("bad", "good")
    bad, good = {**bad, "id": 7}, {**good, "id": "7"}
    home = tmp_path / "number"
    use_home(monkeypatch, home)
    save_jobs([bad])
    assert "no job" in cron_agent.apply_job_action("pause", "none")  # leaves the lock's file
    for _ in range(2):  # the file as found, then put back after its import
        _leave_job_file(home, [good])
        assert load_jobs() == [bad, good]
        assert "no job" in cron_agent.apply_job_action("pause", "none")  # imports the file
        assert _stored_jobs(home) == [bad, good] and "jobs.json" not in _job_files(home)
    assert cron_agent.tick(good["next_run_at"] + 1) == 1
    bad, good = load_jobs()
    assert bad["enabled"] is False and bad["last_summary"].startswith("disabled: malformed job:")
    assert good["id"] == "7" and good["last_summary"] == "good"
    _insert_rows(home, [("x", "no json")])
    _leave_job_file(home, [good])
    with cron_agent._jobs_lock(blocking=True):
        assert "jobs.json" in _job_files(home) and len(_insert_rows(home, [])) == 3


@pytest.mark.timeout(300)
def test_a_listing_that_meets_the_import_lists_a_store_that_existed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reader between its two reads while the job file is imported lists the table alone.

    It has read the job file when the first change of the store imports
    the file, removes the file's job and creates another.  The table it
    then reads is the whole store: the removed job is not listed beside
    the new one, two jobs the store never held together.
    """
    (old,) = _records("old")
    home = tmp_path / "upgraded"
    _leave_job_file(home, [old])
    parked, go = tmp_path / "parked", tmp_path / "go"
    reader = _start(home, parked, _PAUSED_READER, str(go))
    try:
        deadline = time.monotonic() + 120
        while not parked.exists():
            assert reader.poll() is None and time.monotonic() < deadline, (
                "the reader did not start"
            )
            time.sleep(0.01)
        use_home(monkeypatch, home)
        assert cron_agent.apply_job_action("remove", old["id"]) == ""
        assert "created" in yaml.safe_load(
            cron_job("create", name="new", command="echo new", schedule="every 1h"),
        )
        go.touch()
        stdout, stderr = reader.communicate(timeout=120)
    finally:
        go.touch()
        _reap([reader])
    assert reader.returncode == 0, stderr
    assert json.loads(stdout) == ["new"]


def test_rows_that_are_no_jobs_are_skipped_and_a_row_that_is_no_json_is_never_overwritten(
    tmp_path: Path,
) -> None:
    """What the table holds besides jobs is treated as it was in the job file.

    An entry that is not an object with an id is not listed and goes
    with the next save.  A row that cannot be parsed makes the store
    damaged: listings are empty, writers refuse, and the rows stay.
    """
    (job,) = _records("mine")
    save_jobs([job])
    assert len(_insert_rows(tmp_path, [("", '"text"'), ("", '{"name": "no id"}')])) == 3
    assert load_jobs() == [job]
    assert cron_agent.apply_job_action("pause", job["id"]) == ""
    assert _stored_jobs(tmp_path) == [{**job, "enabled": False}]
    rows = _insert_rows(tmp_path, [("torn", '{"id": "torn", ')])
    assert load_jobs() == []
    with pytest.raises(ValueError, match="the cron job store cannot be read"):
        load_jobs(strict=True)
    assert "cannot be read" in cron_job("create", name="new", command="echo 2", schedule="1h")
    assert "cannot be read" in cron_agent.apply_job_action("remove", job["id"])
    assert cron_agent.tick(2_000_000_000.0) == 0
    assert _insert_rows(tmp_path, []) == rows and len(rows) == 2


def test_jobs_are_adopted_from_a_previous_home_whichever_store_holds_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The daemon's new home takes over the jobs of the old one from its file, its table or both.

    The old home may be one no release with the table has run from (the
    job file only), one whose jobs are in its ``history.db``, or one
    with jobs in both; its database may predate the table or be no
    database at all.  It is only read: nothing in it is imported, moved
    or created.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Path.home() on Windows
    marker = tmp_path / ".kiss-web-home"
    in_file, in_table, shared, also_in_file, older, broken = _records(
        "in the file", "in the table", "in both", "file beside the table", "older", "broken",
    )
    homes = {name: tmp_path / f".{name}" for name in ("file", "both", "older", "broken", "kiss")}
    # A home with the job file only.
    file_store = _leave_job_file(homes["file"], [in_file])
    # A home with jobs in its table and a job file beside it: one job the
    # table lacks and one it has, which the table's record stands for.
    use_home(monkeypatch, homes["both"])
    save_jobs([in_table, shared])
    both_store = _leave_job_file(
        homes["both"], [{**shared, "command": "echo stale"}, also_in_file],
    )
    # A home whose database is from before the table, and one whose
    # database cannot be opened.
    older_store = _leave_job_file(homes["older"], [older])
    with contextlib.closing(sqlite3.connect(homes["older"] / "history.db")) as db:
        db.execute("CREATE TABLE task_history (id TEXT)")
    broken_store = _leave_job_file(homes["broken"], [broken])
    (homes["broken"] / "history.db").write_bytes(b"not a database" * 100)
    untouched = {
        store: store.read_bytes() for store in (file_store, both_store, older_store, broken_store)
    }

    use_home(monkeypatch, homes["kiss"])
    adopted = {}
    for name in ("file", "both", "older", "broken"):
        marker.write_text(f"{homes[name]}\n")
        adopted[name] = cron_agent.adopt_previous_home_jobs()
    assert adopted == {
        "file": ["in the file"],
        "both": ["in the table", "in both", "file beside the table"],
        "older": ["older"],
        # A store that cannot be read as a whole is not adopted in part.
        "broken": [],
    }
    assert marker.read_text() == f"{homes['kiss']}\n"
    mine = {job["name"]: job["command"] for job in _stored_jobs(homes["kiss"])}
    assert mine == {
        "in the file": "echo in the file", "in the table": "echo in the table",
        "in both": "echo in both", "file beside the table": "echo file beside the table",
        "older": "echo older",
    }
    with pytest.raises(ValueError, match="the cron job store cannot be read"):
        load_jobs(strict=True, home=homes["broken"])
    assert {store: store.read_bytes() for store in untouched} == untouched
    assert not (homes["file"] / "history.db").exists()
    assert _stored_jobs(homes["both"]) == [in_table, shared]
    assert (homes["broken"] / "history.db").read_bytes() == b"not a database" * 100
