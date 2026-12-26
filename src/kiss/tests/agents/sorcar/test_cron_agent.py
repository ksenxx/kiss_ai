# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Hermes-style cron automations (cron_agent).

Everything runs against the real job store (the ``cron`` table of
``history.db``) of an isolated ``KISS_HOME`` — no mocks or test
doubles (``monkeypatch`` is used only to isolate environment
variables, the history database's path, ``sys.argv``, and the
module-level daemon-socket default between tests, and to capture the
daemon submission a prompt job would perform).  A real LLM run of a
prompt job needs a live kiss-web daemon and LLM endpoint, which are
unavailable (and non-deterministic) in unit tests: the failure path
is covered via ``_execute_job``'s exception handling, and the
successful / silent paths — including the generated SEA the daemon
would apply — via ``test_prompt_job_runs_as_generated_sea`` and
``test_prompt_sea_defaults_and_silent_result`` (timeouts are covered
in ``test_cron_concurrent_runs``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shlex
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Iterator
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
import yaml
from websockets.sync.server import ServerConnection

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.sorcar import cron_agent
from kiss.agents.sorcar.cron_agent import (
    compute_next_run,
    cron_job,
    is_one_shot,
    load_jobs,
    main,
    start_scheduler_thread,
    tick,
)
from kiss.agents.sorcar.sea_settings import WORKER_DEFAULTS
from kiss.core import tool_interrupt
from kiss.core.config import kiss_home
from kiss.tests.agents.sorcar.test_audit0903_stop_timeout_lost_result import (
    _TOKEN,
    _FakeDaemon,
    _StopKillDaemon,
)
from kiss.tests.agents.sorcar.test_dispatch_stop_cascade import _RecordingDaemon
from kiss.tests.conftest import (
    is_root,
    nproc_limit_lowered_to_one,
    posix_only,
    source_pinned_env,
    thread_start_can_be_starved,
    wait_for,
)
from kiss.tests.persistence_helpers import use_home
from kiss.tests.server.pause import Pause, Pauses, any_call


@pytest.fixture(autouse=True)
def _isolated_kiss_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point KISS_HOME at a per-test temp dir so the job store is isolated.

    Also resets the module-level daemon endpoint default so a scheduler
    started by one test cannot redirect another test's prompt jobs.
    """
    use_home(monkeypatch, tmp_path)
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    return tmp_path


class _AnsweringDaemon(_FakeDaemon):
    """A daemon stand-in that keeps every ``run`` command and ends the run with :attr:`result`.

    :attr:`runs` holds the ``run`` commands in the order they arrived;
    :attr:`result` is the ``(text, success)`` the next run ends with.
    """

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self.result: tuple[str, bool] = ("done", True)
        super().__init__()

    def _serve(self, ws: ServerConnection) -> None:
        auth = self._recv(ws)
        if auth is None or auth.get("type") != "auth":
            return
        self._send(ws, {"type": "auth_ok", "local": auth.get("token") == _TOKEN})
        run_cmd = self._recv(ws)
        if run_cmd is None:
            return
        self.runs.append(run_cmd)
        self._handle(ws, run_cmd.get("tabId", ""))

    def _handle(self, ws: ServerConnection, tab_id: str) -> None:
        text, success = self.result
        self._send(ws, {"type": "status", "running": True, "tabId": tab_id})
        self._send(ws, {
            "type": "result", "tabId": tab_id, "taskId": "task-answered", "success": success,
            "text": text, "cost": "$0.0000", "total_tokens": 0, "step_count": 0,
        })
        self._send(ws, {"type": "status", "running": False, "tabId": tab_id})
        while self._recv(ws) is not None:  # until the client hangs up
            pass


@pytest.fixture
def prompt_daemon(monkeypatch: pytest.MonkeyPatch) -> Iterator[_AnsweringDaemon]:
    """An :class:`_AnsweringDaemon` that the test's prompt jobs reach, closed after the test."""
    daemon = _AnsweringDaemon()
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    try:
        yield daemon
    finally:
        daemon.close()


def _stored_jobs(home: Path) -> list[dict[str, Any]]:
    """Return the job records in the ``cron`` table of *home*'s ``history.db``, oldest first.

    Read through a connection of the test's own, so that where the jobs
    are kept is not taken on trust from the store functions.
    """
    with contextlib.closing(sqlite3.connect(home / "history.db")) as db:
        return [json.loads(row[0]) for row in db.execute("SELECT job FROM cron ORDER BY rowid")]


PACIFIC = "PST8PDT,M3.2.0,M11.1.0"
"""Pacific time as a POSIX ``TZ`` rule, which needs no zone database on the machine."""


def _set_machine_zone(patch: pytest.MonkeyPatch, zone: str) -> None:
    """Make *zone* (a POSIX ``TZ`` value) the machine's local time zone."""
    patch.setenv("TZ", zone)
    time.tzset()


@pytest.fixture
def pacific_machine() -> Iterator[pytest.MonkeyPatch]:
    """Run the test on a machine whose local time is Pacific; restore the zone afterwards.

    Schedules are evaluated in the machine's local time, which the C
    library reads from ``TZ`` (``time.tzset``: POSIX only, so the test
    is skipped on Windows).  The yielded patch moves the machine to
    another zone (:func:`_set_machine_zone`).
    """
    if not hasattr(time, "tzset"):
        pytest.skip("POSIX-only: time.tzset")
    with pytest.MonkeyPatch.context() as patch:
        _set_machine_zone(patch, PACIFIC)
        yield patch
    time.tzset()


def _ts(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> float:
    """Return the epoch timestamp of a local-time (schedule-time) datetime."""
    return datetime(year, month, day, hour, minute).timestamp()


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> float:
    """Return the epoch timestamp of a UTC datetime."""
    return datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp()


def _create(yaml_text: str) -> dict:
    """Parse a cron_job YAML reply and return the created-job dict."""
    parsed = yaml.safe_load(yaml_text)
    assert "created" in parsed, parsed
    return dict(parsed["created"])


def _set_job_fields(job_id: str, **fields: object) -> None:
    """Rewrite stored fields of one job directly in the job store."""
    jobs = load_jobs()
    for job in jobs:
        if job["id"] == job_id:
            job.update(fields)
    cron_agent.save_jobs(jobs)


def _run_due(job_id: str, **fields: object) -> dict[str, Any]:
    """Make one job due (with *fields* rewritten), run a tick and return the job as stored."""
    _set_job_fields(job_id, next_run_at=1.0, **fields)
    assert tick(2.0) == 1
    return next(job for job in load_jobs() if job["id"] == job_id)


def _run_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
             *argv: str) -> str:
    monkeypatch.setattr(sys, "argv", ["kiss-cron", *argv])
    main()
    return str(capsys.readouterr().out)


def _cron_thread() -> threading.Thread | None:
    """Return the live kiss-cron scheduler thread, if any."""
    for thread in threading.enumerate():
        if thread.name == "kiss-cron-scheduler" and thread.is_alive():
            return thread
    return None


def _stop_scheduler(stop_event: cron_agent.SchedulerStop) -> None:
    """Stop the scheduler *stop_event* started, and its runs, and check that thread exited."""
    cron_agent.stop_scheduler_thread(stop_event)
    assert not stop_event.thread.is_alive()


def test_interval_schedules() -> None:
    assert compute_next_run("every 30m", 1000.0) == 1000.0 + 1800.0
    assert compute_next_run("every 2h", 0.0) == 7200.0
    assert compute_next_run("Every 1d", 5.0) == 5.0 + 86400.0
    assert compute_next_run("every  45 s", 0.0) == 45.0
    assert not is_one_shot("every 30m")


def test_one_shot_duration_and_iso() -> None:
    assert compute_next_run("30m", 100.0) == 100.0 + 1800.0
    assert compute_next_run("2 h", 0.0) == 7200.0
    assert is_one_shot("30m")
    future = compute_next_run("2999-01-15T14:00", 0.0)
    assert future == _ts(2999, 1, 15, 14, 0)
    assert is_one_shot("2999-01-15T14:00")
    assert compute_next_run("2001-01-15T14:00", _ts(2020, 1, 1)) is None


def test_schedule_times_are_the_machines_local_time(pacific_machine: pytest.MonkeyPatch) -> None:
    # On a Pacific machine "0 9 * * *" is 9:00 Pacific: 16:00 UTC under PDT,
    # 17:00 UTC under PST.
    summer = compute_next_run("0 9 * * *", _utc(2026, 9, 26, 12, 0))
    assert summer == _utc(2026, 9, 26, 16, 0)
    winter = compute_next_run("0 9 * * *", _utc(2026, 12, 1, 12, 0))
    assert winter == _utc(2026, 12, 1, 17, 0)
    # After 9:00 PDT the next run is tomorrow's 9:00 PDT.
    assert compute_next_run("0 9 * * *", _utc(2026, 9, 26, 16, 1)) == _utc(2026, 9, 27, 16, 0)
    # Offset-less ISO timestamps are local; explicit offsets are honored.
    assert compute_next_run("2030-07-01T09:00", 0.0) == _utc(2030, 7, 1, 16, 0)
    assert compute_next_run("2030-07-01T09:00+00:00", 0.0) == _utc(2030, 7, 1, 9, 0)
    assert cron_agent.format_schedule_time(_utc(2026, 9, 27, 12, 0)) == "2026-09-27 05:00:00 PDT"
    assert cron_agent.format_schedule_time(_utc(2026, 12, 1, 17, 0)) == "2026-12-01 09:00:00 PST"
    # The same schedules on a machine in India (UTC+5:30, no DST) are 9:00 there.
    _set_machine_zone(pacific_machine, "IST-5:30")
    assert compute_next_run("0 9 * * *", _utc(2026, 9, 26, 12, 0)) == _utc(2026, 9, 27, 3, 30)
    assert compute_next_run("2030-07-01T09:00", 0.0) == _utc(2030, 7, 1, 3, 30)
    assert cron_agent.format_schedule_time(_utc(2026, 9, 27, 12, 0)) == "2026-09-27 17:30:00 IST"


def test_schedules_need_no_time_zone_database(tmp_path: Path) -> None:
    """The app starts, and schedules, where the system has no zone files.

    A minimal Linux install (a container image) has no
    ``/usr/share/zoneinfo``; kiss-web once died while importing this
    module (``No time zone found with key America/Los_Angeles``).
    ``PYTHONTZPATH`` naming an empty directory is that machine; local
    time needs no zone database.
    """
    code = (
        "from kiss.agents.sorcar import cron_agent; "
        "print(cron_agent.compute_next_run('0 9 * * *', 0.0) > 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=source_pinned_env(PYTHONTZPATH=str(tmp_path)),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"


@pytest.mark.usefixtures("pacific_machine")
def test_repeated_fall_back_hour_fires_once() -> None:
    # 2026-11-01 01:00 PST is the second pass through 01:xx; the 01:30
    # PDT run already happened, so the next one is tomorrow's 01:30 PST.
    second_pass = datetime.fromisoformat("2026-11-01T01:00:00-08:00").timestamp()
    assert compute_next_run("30 1 * * *", second_pass) == datetime.fromisoformat(
        "2026-11-02T01:30:00-08:00"
    ).timestamp()
    # During the first pass (PDT) the 01:30 PDT occurrence is next.
    first_pass = datetime.fromisoformat("2026-11-01T01:00:00-07:00").timestamp()
    assert compute_next_run("30 1 * * *", first_pass) == first_pass + 1800


@pytest.mark.usefixtures("pacific_machine")
def test_listing_and_run_log_show_local_times() -> None:
    created = _create(cron_job("create", name="brief", schedule="0 5 * * *", command="echo hi"))
    assert created["next_run_at"].endswith((" PDT", " PST"))
    assert created["next_run_at"].split()[1] == "05:00:00"
    listed = yaml.safe_load(cron_job("list"))
    assert listed["jobs"] == [created]
    cron_job("run_now", job_id=created["id"])
    log = (cron_agent._output_dir() / f"{created['id']}.md").read_text(encoding="utf-8")
    assert log.startswith("## ") and log.split(" — ")[0].endswith((" PDT", " PST"))


def test_cron_daily_and_step() -> None:
    now = _ts(2026, 1, 15, 8, 30)  # Thursday
    assert compute_next_run("0 9 * * *", now) == _ts(2026, 1, 15, 9, 0)
    assert compute_next_run("*/15 * * * *", now) == _ts(2026, 1, 15, 8, 45)
    assert not is_one_shot("0 9 * * *")


def test_cron_weekday_range_from_weekend() -> None:
    saturday = _ts(2026, 1, 17, 12, 0)
    assert compute_next_run("0 9 * * 1-5", saturday) == _ts(2026, 1, 19, 9, 0)


def test_cron_sunday_as_seven() -> None:
    thursday = _ts(2026, 1, 15, 0, 0)
    assert compute_next_run("0 0 * * 7", thursday) == _ts(2026, 1, 18, 0, 0)


def test_cron_dom_dow_or_rule() -> None:
    # Both day fields restricted: fire on the 13th OR on Friday,
    # whichever comes first.  From Thu 2026-01-15 the next Friday is
    # Jan 16, before the next 13th (Feb 13).
    now = _ts(2026, 1, 15, 1, 0)
    assert compute_next_run("0 0 13 * 5", now) == _ts(2026, 1, 16, 0, 0)


def test_cron_lists_ranges_and_month() -> None:
    now = _ts(2026, 1, 15, 10, 0)
    assert compute_next_run("30 6,18 * * *", now) == _ts(2026, 1, 15, 18, 30)
    assert compute_next_run("0 0 1 3 *", now) == _ts(2026, 3, 1, 0, 0)
    assert compute_next_run("0-5/2 12 * * *", now) == _ts(2026, 1, 15, 12, 0)


def test_cron_never_matches_returns_none() -> None:
    # February 30th does not exist, so no match within the scan horizon.
    assert compute_next_run("0 0 30 2 *", _ts(2026, 1, 1)) is None


def test_cron_leap_day_found_across_years() -> None:
    # Regression: the scan horizon must cover the gap to the next leap day.
    assert compute_next_run("0 0 29 2 *", _ts(2025, 3, 1)) == _ts(2028, 2, 29)
    # 2100 is no leap year: the leap day after 2096's is eight years on.
    assert compute_next_run("0 0 29 2 *", _ts(2097, 1, 1)) == _ts(2104, 2, 29)


def test_cron_full_range_dom_is_still_restricted() -> None:
    # Regression: Vixie cron keys the dom/dow OR rule on the literal '*',
    # so '1-31' counts as restricted and the OR rule applies.
    tuesday = _ts(2026, 1, 6, 1, 0)
    assert compute_next_run("0 0 1-31 * 1", tuesday) == _ts(2026, 1, 7, 0, 0)
    # A literal '*' dom with restricted dow requires the dow to match.
    assert compute_next_run("0 0 * * 1", tuesday) == _ts(2026, 1, 12, 0, 0)


@pytest.mark.parametrize(
    "schedule",
    [
        "whenever I feel like it",
        "* * * *",
        "61 * * * *",
        "* 24 * * *",
        "*/0 * * * *",
        "5-1 * * * *",
        "a,b * * * *",
        "every 5 weeks",
        # Digits to str.isdigit() that int() refuses.
        "² * * * *",
        "1-² * * * *",
        "*/² * * * *",
    ],
)
def test_invalid_schedules_raise(schedule: str) -> None:
    with pytest.raises(ValueError, match="Unsupported schedule"):
        compute_next_run(schedule, 0.0)


def test_create_list_pause_resume_remove(tmp_path: Path) -> None:
    job = _create(cron_job(
        "create", name="hello", command="echo hi", schedule="every 5m",
    ))
    assert job["enabled"] is True and not job.get("one_shot")
    stored = load_jobs()
    assert len(stored) == 1 and stored[0]["name"] == "hello"
    # The job is a row of the ``cron`` table of the home's history.db, and no file.
    assert [row["id"] for row in _stored_jobs(tmp_path)] == [job["id"]]
    assert not (tmp_path / "cron" / "jobs.json").exists()

    listing = yaml.safe_load(cron_job("list"))
    assert listing["jobs"][0]["id"] == job["id"]
    assert "next_run_at" in listing["jobs"][0]

    assert yaml.safe_load(cron_job("pause", job_id=job["id"])) == {"pause": job["id"]}
    assert load_jobs()[0]["enabled"] is False
    assert yaml.safe_load(cron_job("resume", job_id=job["id"])) == {"resume": job["id"]}
    assert load_jobs()[0]["enabled"] is True

    assert yaml.safe_load(cron_job("remove", job_id=job["id"])) == {"remove": job["id"]}
    assert load_jobs() == []


def test_default_jobs_are_seeded_once_per_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh home gets the 6-hourly /recommendations and the 8am /good_morning jobs, once.

    The seed is recorded in the cron directory, so a job the user later
    removes, pauses or reschedules is never re-created or reset; a job
    the user has under a default's name (even paused) stands untouched;
    a corrupt or missing record re-seeds without duplicating; a store
    that cannot be written, or whose record cannot be, is left alone
    without an exception.
    """
    from kiss.agents.sorcar import persistence

    names = [spec["name"] for spec in cron_agent.DEFAULT_JOBS]
    assert cron_agent.seed_default_jobs() == names
    recommend, morning = load_jobs()
    assert recommend["name"] == (
        "Recommendations: fifty suggested tasks from your recent work and apps"
    )
    assert recommend["prompt"] == "/recommendations now" and recommend["command"] == ""
    assert recommend["schedule"] == "0 */6 * * *"
    assert recommend["deliver"] == "none" and recommend["enabled"] is True
    # No budget or time limit of its own: a run gets the defaults of Settings.
    assert "max_budget" not in recommend and recommend["timeout"] == 0.0
    assert recommend["in_chat"] is False
    assert morning["prompt"] == "/good_morning now" and morning["schedule"] == "0 8 * * *"
    assert morning["in_chat"] is True and morning["deliver"] == "none"
    assert "max_budget" not in morning and morning["timeout"] == 0.0
    assert cron_agent._job_view(morning)["in_chat"] is True
    assert "in_chat" not in cron_agent._job_view(recommend)
    assert json.loads(cron_agent._seeded_defaults_path().read_text()) == sorted(names)
    # Idempotent; the user's edits and removal stand.
    assert cron_agent.seed_default_jobs() == []
    assert len(load_jobs()) == 2
    assert cron_job("pause", job_id=recommend["id"])
    assert cron_agent.seed_default_jobs() == []
    assert load_jobs()[0]["enabled"] is False
    cron_job("remove", job_id=recommend["id"])
    cron_job("remove", job_id=morning["id"])
    assert cron_agent.seed_default_jobs() == [] and load_jobs() == []
    # A corrupt or missing record seeds again, but a job the user has
    # under a default's name is kept as it is, paused included.
    mine = _create(cron_job(
        "create", name=names[0], prompt="my own prompt", schedule="every 2h",
    ))
    cron_job("pause", job_id=mine["id"])
    cron_agent._seeded_defaults_path().write_text("{not json")
    assert cron_agent.seed_default_jobs() == names
    kept, morning2 = load_jobs()
    assert kept["id"] == mine["id"] and kept["prompt"] == "my own prompt"
    assert kept["enabled"] is False
    assert morning2["prompt"] == "/good_morning now"
    cron_agent._seeded_defaults_path().unlink()
    assert cron_agent.seed_default_jobs() == names and len(load_jobs()) == 2
    # A default renamed by a later version is the same default: a job
    # under its former name is kept and nothing is seeded beside it, and
    # a record naming the former name means it was seeded, so removing
    # or editing that job never brings the default back.
    formers = list(cron_agent.FORMER_DEFAULT_NAMES)
    assert [cron_agent.FORMER_DEFAULT_NAMES[f] for f in formers] == [names[0]] * 3
    former = formers[-1]
    for job in load_jobs():
        cron_job("remove", job_id=job["id"])
    cron_agent._seeded_defaults_path().unlink()
    old_name = _create(cron_job(
        "create", name=former, prompt="/recommendations now", schedule="0 */6 * * *",
    ))
    assert cron_agent.seed_default_jobs() == names
    old_kept, morning3 = load_jobs()
    assert old_kept["id"] == old_name["id"]
    assert morning3["prompt"] == "/good_morning now"
    cron_agent._seeded_defaults_path().write_text(json.dumps([former, names[1]]))
    cron_job("remove", job_id=old_kept["id"])
    assert cron_agent.seed_default_jobs() == []
    assert [j["id"] for j in load_jobs()] == [morning3["id"]]
    # A one-shot with a default's prompt under its own name is not that
    # default: the recurring job is seeded beside it.
    cron_agent._seeded_defaults_path().unlink()
    once = _create(cron_job(
        "create", name="once", prompt="/recommendations now", schedule="30m",
    ))
    assert cron_agent.seed_default_jobs() == names
    assert sorted(j["name"] for j in load_jobs()) == sorted([*names, "once"])
    assert next(j for j in load_jobs() if j["name"] == names[0])["id"] != once["id"]
    # A store that cannot be read or parsed (the job file an earlier
    # release left, damaged) is the user's schedules (load_jobs() reads
    # it as empty): the file and the table are left as they are.
    cron_agent._seeded_defaults_path().unlink()
    store = cron_agent._legacy_jobs_path()
    in_table = _stored_jobs(tmp_path)
    store.write_text("{not a list")
    assert cron_agent.seed_default_jobs() == []
    assert store.read_text() == "{not a list" and _stored_jobs(tmp_path) == in_table
    user_store = json.dumps([{**in_table[0], "id": "theirs01", "name": "theirs"}])
    store.write_text(user_store)
    # chmod cannot make a file unreadable on Windows, nor to root.
    if sys.platform != "win32" and not is_root():
        store.chmod(0o000)
        try:
            assert cron_agent.seed_default_jobs() == []
        finally:
            store.chmod(0o600)
        assert store.read_text() == user_store and _stored_jobs(tmp_path) == in_table
        assert not cron_agent._seeded_defaults_path().exists()
    store.unlink()
    # A malformed job in the store (its next run is no time) costs the
    # defaults nothing: the one it duplicates is refused with a warning,
    # the other is seeded beside it.
    for job in load_jobs():
        cron_job("remove", job_id=job["id"])
    broken = _create(cron_job(
        "create", name="odd", prompt="/recommendations now", schedule="0 */6 * * *",
        deliver="none",
    ))
    jobs = load_jobs()
    jobs[0]["next_run_at"] = "invalid"
    cron_agent.save_jobs(jobs)
    assert cron_agent.seed_default_jobs() == [names[1]]
    odd, morning4 = load_jobs()
    assert odd["id"] == broken["id"] and morning4["name"] == names[1]
    for job in (odd, morning4):
        cron_job("remove", job_id=job["id"])
    # An unwritable store (another writer keeps the database to itself for
    # the whole wait, shortened here): nothing seeded, nothing raised, and
    # the record names no default.
    cron_agent._seeded_defaults_path().unlink(missing_ok=True)
    monkeypatch.setattr(persistence, "_BUSY_TIMEOUT_MS", 300)
    with contextlib.closing(
        sqlite3.connect(tmp_path / "history.db", isolation_level=None, timeout=1)
    ) as peer:
        peer.execute("BEGIN IMMEDIATE")
        assert cron_agent.seed_default_jobs() == []
        assert load_jobs() == []
    assert json.loads(cron_agent._seeded_defaults_path().read_text()) == []
    # A record that cannot be written (the cron directory is read-only)
    # where the database can: nothing seeded either, or a default the user
    # then removed would be seeded again by every later start.
    cron_agent._seeded_defaults_path().unlink()
    # chmod cannot make a directory unwritable on Windows, nor to root.
    if sys.platform != "win32" and not is_root():
        cron_agent._cron_dir().chmod(0o500)
        try:
            assert cron_agent.seed_default_jobs() == []
            assert load_jobs() == []
        finally:
            cron_agent._cron_dir().chmod(0o700)
        assert not cron_agent._seeded_defaults_path().exists()


def _seeding_a_default(frame_locals: dict[str, Any]) -> bool:
    """Whether the ``_create_or_ensure`` call entered is the seed of the first default."""
    return bool(frame_locals["name"] == cron_agent.DEFAULT_JOBS[0]["name"])


def test_seed_keeps_user_job_created_while_seeding() -> None:
    """A job the user creates under a default's name while seeding runs stands alone.

    The seed's by-name look-up and its insertion must be one store
    transaction: held at the entry of ``_create_or_ensure`` after a
    look-up that saw no such job, the seeding thread must not add an
    active default beside the job ``cron_job("create")`` put under that
    name meanwhile (and paused), which is the user's own and stands as
    it is.
    """
    names = [spec["name"] for spec in cron_agent.DEFAULT_JOBS]
    outcome: list[list[str]] = []
    worker = threading.Thread(target=lambda: outcome.append(cron_agent.seed_default_jobs()))
    with Pause(cron_agent._create_or_ensure.__code__, _seeding_a_default) as held:
        worker.start()
        try:
            assert held.paused.wait(30), "seeding never reached the store transaction"
            mine = _create(cron_job(
                "create", name=names[0], command="printf mine", schedule="every 2h",
            ))
            assert yaml.safe_load(cron_job("pause", job_id=mine["id"])) == {"pause": mine["id"]}
        finally:
            held.release()
            worker.join(30)
    assert not worker.is_alive() and outcome == [names]
    same_name = [(j["id"], j["enabled"]) for j in load_jobs() if j["name"] == names[0]]
    assert same_name == [(mine["id"], False)]
    assert [j["name"] for j in load_jobs() if j["name"] != names[0]] == [names[1]]


def test_a_second_seeder_leaves_the_defaults_to_the_one_at_work() -> None:
    """No seeder acts on a record of seeded defaults that another has since written.

    The record was read before, and outside, any lock.  A seeder held
    between that read and its first insertion went on from what it had
    read: after a second seeder (another daemon starting on the home)
    had seeded the defaults and the user had removed them, it created
    them again, although the record named them by then (audit
    2026-11-21, S3 F2).  The read, the insertions and the write of the
    record are one transaction under a lock of its own, so the second
    seeder finds the first at work and seeds nothing.
    """
    names = [spec["name"] for spec in cron_agent.DEFAULT_JOBS]
    outcome: list[list[str]] = []
    worker = threading.Thread(target=lambda: outcome.append(cron_agent.seed_default_jobs()))
    with Pause(cron_agent._create_or_ensure.__code__, _seeding_a_default) as held:
        worker.start()
        try:
            assert held.paused.wait(30), "seeding never reached the store transaction"
            assert cron_agent.seed_default_jobs() == [], "seeded beside the seeder at work"
            assert load_jobs() == []
        finally:
            held.release()
            worker.join(30)
    assert not worker.is_alive() and outcome == [names]
    assert [j["name"] for j in load_jobs()] == names
    # Seeded once: what the user removes now stays removed.
    for job in load_jobs():
        cron_job("remove", job_id=job["id"])
    assert cron_agent.seed_default_jobs() == [] and load_jobs() == []


def test_jobs_follow_the_daemon_between_brand_homes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """A daemon started from another home than the last one adopts that home's jobs.

    ``~/.kiss`` and ``~/.s10s`` are two stores and only the running
    daemon's ticks: the 2026-10-05 and 2026-10-25 brand flips orphaned
    every job of the other store.  The start-up hand-over records the
    daemon's home in ``~/.kiss-web-home`` and copies the previous home's
    jobs this store lacks, by name, with a fresh next run.
    """
    names = [spec["name"] for spec in cron_agent.DEFAULT_JOBS]
    former = list(cron_agent.FORMER_DEFAULT_NAMES)[-1]
    # A KISS_HOME outside $HOME (this test session's) is nobody's brand
    # home: no marker, no hand-over.
    assert kiss_home().parent != Path.home()
    assert cron_agent.adopt_previous_home_jobs() == []
    assert not (kiss_home().parent / ".kiss-web-home").exists()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Path.home() on Windows
    marker = tmp_path / ".kiss-web-home"
    kiss, s10s = tmp_path / ".kiss", tmp_path / ".s10s"
    # First start ever, then a restart from the same home: nothing to adopt.
    use_home(monkeypatch, kiss)
    assert cron_agent.adopt_previous_home_jobs() == []
    assert marker.read_text() == f"{kiss}\n"
    assert cron_agent.adopt_previous_home_jobs() == []
    # A brand install moves the daemon to ~/.s10s while ~/.kiss never
    # had a store: the marker moves on and nothing is adopted.
    use_home(monkeypatch, s10s)
    assert cron_agent.adopt_previous_home_jobs() == []
    assert marker.read_text() == f"{s10s}\n"
    # The user schedules their jobs in ~/.s10s: a daily one, a paused
    # interval one, the recommendations default under its former name,
    # a pending one-shot and a one-shot that has run.
    readme = _create(cron_job(
        "create", name="Daily README update", prompt="update the READMEs",
        schedule="0 4 * * *", deliver="none",
    ))
    tests = _create(cron_job(
        "create", name="Run the tests", command="pytest -q", schedule="every 2h",
    ))
    cron_job("pause", job_id=tests["id"])
    _create(cron_job("create", name=former, prompt="/recommendations now", schedule="0 */6 * * *"))
    # A one-shot whose deadline is in the past by now cannot be created:
    # it is made pending at a fixed time before the simulated start below.
    once = _create(cron_job("create", name="once", prompt="say hi", schedule="30m"))
    _set_job_fields(
        once["id"], schedule="2027-03-01T09:00:00", next_run_at=_ts(2027, 3, 1, 9, 0),
    )
    done = _create(cron_job("create", name="done", prompt="said hi", schedule="30m"))
    _set_job_fields(done["id"], enabled=False, next_run_at=None, last_status="ok")
    _set_job_fields(readme["id"], failure_streak=3, last_status="error")
    # Meanwhile an rsorcar deploy moves the daemon back to ~/.kiss, whose
    # store has its own recommendations job (current name) and a job
    # that happens to share the README job's id.
    use_home(monkeypatch, kiss)
    mine = _create(cron_job(
        "create", name=names[0], prompt="/recommendations now", schedule="0 */6 * * *",
    ))
    _set_job_fields(mine["id"], id=readme["id"])
    now = _ts(2027, 6, 1, 12, 0)
    with caplog.at_level("INFO", logger=cron_agent.__name__):
        assert cron_agent.adopt_previous_home_jobs(now=now) == [
            "Daily README update", "Run the tests", "once", "done",
        ]
    assert f"adopted 4 job(s) from the previous home {s10s}" in caplog.text
    assert marker.read_text() == f"{kiss}\n"
    kept, adopted_readme, adopted_tests, adopted_once, adopted_done = load_jobs()
    assert kept["id"] == readme["id"] and kept["name"] == names[0]
    assert adopted_readme["id"] != readme["id"] and len(adopted_readme["id"]) == 8
    assert adopted_readme["prompt"] == "update the READMEs"
    assert adopted_readme["next_run_at"] == _ts(2027, 6, 2, 4, 0)
    assert adopted_readme["failure_streak"] == 0 and adopted_readme["last_status"] == "error"
    assert adopted_tests["id"] == tests["id"] and adopted_tests["enabled"] is False
    assert adopted_tests["command"] == "pytest -q"
    assert adopted_tests["next_run_at"] == now + 2 * 3600
    # A one-shot keeps its deadline; one that ran stays finished: it
    # cannot be resumed and does not stand in the way of a new job under
    # its name.  The ~/.s10s store itself is untouched.
    assert adopted_once["id"] == once["id"]
    assert adopted_once["next_run_at"] == _ts(2027, 3, 1, 9, 0) and adopted_once["enabled"]
    assert adopted_done["next_run_at"] is None and adopted_done["enabled"] is False
    assert "already ran" in cron_job("resume", job_id=adopted_done["id"])
    again = _create(cron_job("create", name="done", prompt="say hi again", schedule="1h"))
    assert again["id"] != adopted_done["id"]
    use_home(monkeypatch, s10s)
    assert len(load_jobs()) == 5
    # Flipping back: ~/.s10s has every ~/.kiss job by name already, and a
    # damaged store of its own on a later flip is left as it is (the
    # marker still moves on), with a warning instead of a start-up error.
    assert cron_agent.adopt_previous_home_jobs(now=now) == []
    assert len(load_jobs()) == 5
    use_home(monkeypatch, kiss)
    assert cron_agent.adopt_previous_home_jobs(now=now) == []
    use_home(monkeypatch, s10s)
    cron_agent._legacy_jobs_path().write_text("{not a list")
    with caplog.at_level("WARNING", logger=cron_agent.__name__):
        assert cron_agent.adopt_previous_home_jobs(now=now) == []
    assert "could not adopt the cron jobs of the previous home" in caplog.text
    assert cron_agent._legacy_jobs_path().read_text() == "{not a list"
    assert len(_stored_jobs(s10s)) == 5
    assert marker.read_text() == f"{s10s}\n"


def test_cli_daemon_adopts_previous_home_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``kiss-cron --daemon`` hands over the previous home's jobs like kiss-web does."""
    kiss, s10s = tmp_path / ".kiss", tmp_path / ".s10s"
    use_home(monkeypatch, s10s)
    _create(cron_job("create", name="Run the tests", command="pytest -q", schedule="every 2h"))
    (tmp_path / ".kiss-web-home").write_text(f"{s10s}\n")
    env = source_pinned_env(HOME=str(tmp_path), USERPROFILE=str(tmp_path), KISS_HOME=str(kiss))
    log = tmp_path / "daemon.log"
    adopted_line = f"adopted 1 job(s) from the previous home {s10s}: Run the tests"
    with log.open("w") as stderr:
        daemon = subprocess.Popen(
            [sys.executable, "-m", "kiss.agents.sorcar.cron_agent", "--daemon",
             "--interval", "999"],
            env=env, stdout=subprocess.DEVNULL, stderr=stderr,
        )
    try:
        use_home(monkeypatch, kiss)
        # The hand-over logs after it committed the jobs: wait for the log.
        assert wait_for(lambda: adopted_line in log.read_text(), 60)
        (adopted,) = load_jobs()
        assert adopted["name"] == "Run the tests" and adopted["command"] == "pytest -q"
        assert (tmp_path / ".kiss-web-home").read_text() == f"{kiss}\n"
    finally:
        daemon.terminate()
        daemon.wait(timeout=30)


def test_in_chat_prompt_job_is_submitted_as_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt_daemon: _AnsweringDaemon,
) -> None:
    """An ``in_chat`` job's prompt reaches the daemon verbatim as a chat message.

    No preamble, no pinned SEA (the daemon's own slash dispatch runs
    ``/good_morning now``), the job's model and work directory, no
    budget (the run gets the default of Settings; a ``max_budget`` or
    ``timeout`` an older version stored on the job is not sent) and no
    time limit; the chat's answer is the job's summary, a [SILENT] one
    is silent, and a failed run or an unreachable daemon is an error.
    A job that names no model sends none: the run gets the default
    model of Settings.
    """
    work_dir = tmp_path / "run"
    work_dir.mkdir()
    job = {
        "id": "abcd1234", "name": "morning", "prompt": "/good_morning now",
        "model_name": "some-model", "max_budget": 0.5, "timeout": 300.0, "in_chat": True,
    }
    prompt_daemon.result = ("<p>Good morning!</p>", True)
    assert cron_agent._run_prompt_job(job, work_dir, work_dir) == (
        "ok", "<p>Good morning!</p>",
    )
    sent = prompt_daemon.runs[0]
    assert sent["prompt"] == "/good_morning now"
    assert sent["seaPath"] == "" and sent["parentTaskId"] == ""
    assert sent["model"] == "some-model" and sent["maxBudget"] is None
    assert sent["workDir"] == str(work_dir)
    assert sent["timeout"] is None
    assert not list(work_dir.iterdir())

    prompt_daemon.result = ("[SILENT]", True)
    assert cron_agent._run_prompt_job(job, work_dir, work_dir) == ("silent", None)
    prompt_daemon.result = ("", False)
    assert cron_agent._run_prompt_job(job, work_dir, work_dir) == (
        "error", "Task failed",
    )
    # A failed run is an error however quiet its summary: a silent
    # status would advance the coverage watermark over an unchecked window.
    prompt_daemon.result = ("[SILENT]", False)
    assert cron_agent._run_prompt_job(job, work_dir, work_dir) == (
        "error", "Task failed",
    )
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(tmp_path / "no-daemon.json"))
    status, text = cron_agent._run_prompt_job(job, work_dir, work_dir)
    assert status == "error" and text is not None
    assert text.startswith("Error: ") and "Cannot connect to the sorcar daemon" in text
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(prompt_daemon.endpoint_file))
    job["model_name"] = ""
    prompt_daemon.result = ("hi", True)
    assert cron_agent._run_prompt_job(job, work_dir, work_dir) == ("ok", "hi")
    assert prompt_daemon.runs[-1]["model"] == "" and prompt_daemon.runs[-1]["maxBudget"] is None
    assert len(prompt_daemon.runs) == 5


def test_resume_completed_one_shot_is_rejected() -> None:
    job = _create(cron_job("create", name="once", command="true", schedule="1h"))
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    reply = yaml.safe_load(cron_job("resume", job_id=job["id"]))
    assert "already ran" in reply["error"]
    assert load_jobs()[0]["enabled"] is False


def test_resume_recomputes_missing_next_run() -> None:
    job = _create(cron_job(
        "create", name="r", command="true", schedule="every 1h",
    ))
    _set_job_fields(job["id"], enabled=False, next_run_at=None)
    cron_job("resume", job_id=job["id"])
    resumed = load_jobs()[0]
    assert resumed["enabled"] is True
    assert resumed["next_run_at"] is not None
    # A stored schedule nobody can read (a store edited by hand), or one with
    # no run left, is the resume's error; the job stays paused.
    for schedule, error in (("sometimes", "Unsupported schedule"), ("0 0 30 2 *", "never fires")):
        _set_job_fields(job["id"], enabled=False, next_run_at=None, schedule=schedule)
        assert error in cron_agent.apply_job_action("resume", job["id"])
        assert load_jobs()[0]["enabled"] is False and load_jobs()[0]["next_run_at"] is None


def test_create_validation_errors() -> None:
    def err(reply: str) -> str:
        return str(yaml.safe_load(reply)["error"])

    assert "name and schedule" in err(cron_job("create", name="x"))
    assert "exactly one of" in err(cron_job(
        "create", name="x", schedule="every 5m",
    ))
    assert "exactly one of" in err(cron_job(
        "create", name="x", schedule="every 5m", prompt="p", command="c",
    ))
    assert "Unsupported schedule" in err(cron_job(
        "create", name="x", schedule="sometimes", command="c",
    ))
    assert "never fires" in err(cron_job(
        "create", name="x", schedule="2001-01-01T00:00", command="c",
    ))
    # A count no float holds is an unsupported schedule, not a crash of the tool.
    # So is one a float holds whose seconds overflow to infinity: the job
    # was created enabled, never due (audit 2026-11-21, S3 F5).
    for count in ("9" * 400, "9" * 305):
        for schedule in (f"every {count}d", f"{count}d"):
            assert "Unsupported schedule" in err(cron_job(
                "create", name="x", schedule=schedule, command="c",
            ))
    assert load_jobs() == []
    assert "not a number" in err(cron_job(
        "create", name="x", schedule="every 5m", command="c", timeout="soon",
    ))


def test_create_refuses_duplicate_of_scheduled_job() -> None:
    first = _create(cron_job(
        "create", name="brief", command="echo hi", schedule="every 1h",
        deliver="telegram:1",
    ))
    # Same work, schedule and delivery under a different name, with
    # incidental whitespace and a different model/timeout: still a duplicate.
    reply = yaml.safe_load(cron_job(
        "create", name="morning brief", command="  echo hi ", schedule=" every 1h",
        deliver="telegram:1 ", model_name="other", timeout="9",
    ))
    assert "already scheduled" in reply["error"]
    assert "same command" in reply["error"]
    assert "remove it first" in reply["error"]
    assert reply["existing"]["id"] == first["id"]
    assert len(load_jobs()) == 1

    # Any difference in the work, schedule or delivery is a new job.
    _create(cron_job(
        "create", name="brief", command="echo hi", schedule="every 2h",
        deliver="telegram:1",
    ))
    _create(cron_job(
        "create", name="brief", command="echo hi", schedule="every 1h",
        deliver="telegram:2",
    ))
    _create(cron_job(
        "create", name="brief", command="echo bye", schedule="every 1h",
        deliver="telegram:1",
    ))
    assert len(load_jobs()) == 4


def test_create_refuses_duplicate_of_paused_prompt_job() -> None:
    first = _create(cron_job(
        "create", name="llm", prompt="say hi", schedule="0 9 * * 1-5",
    ))
    cron_job("pause", job_id=first["id"])
    reply = yaml.safe_load(cron_job(
        "create", name="llm again", prompt="say hi", schedule="0 9 * * 1-5",
    ))
    assert "already paused" in reply["error"]
    assert "same prompt" in reply["error"]
    assert f"job_id={first['id']!r}" in reply["error"]
    assert reply["existing"]["id"] == first["id"]
    assert len(load_jobs()) == 1


def test_create_allows_recreating_finished_job() -> None:
    once = _create(cron_job("create", name="once", command="true", schedule="1h"))
    _set_job_fields(once["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    assert load_jobs()[0]["next_run_at"] is None
    again = _create(cron_job("create", name="once", command="true", schedule="1h"))
    assert again["id"] != once["id"]
    assert len(load_jobs()) == 2

    # A legacy store entry without the compared keys is never a match
    # and never crashes the comparison.
    jobs = load_jobs()
    jobs.append({"id": "legacy", "enabled": True, "next_run_at": 1.0})
    cron_agent.save_jobs(jobs)
    _create(cron_job("create", name="other", command="echo x", schedule="every 1m"))
    assert len(load_jobs()) == 4


def test_cli_create_reports_duplicate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    _run_cli(monkeypatch, capsys, "--create", "a", "--schedule", "every 1m",
             "--command", "echo 1")
    out = _run_cli(monkeypatch, capsys, "--create", "b", "--schedule", "every 1m",
                   "--command", "echo 1")
    assert "already scheduled" in yaml.safe_load(out)["error"]
    assert len(load_jobs()) == 1


def test_unknown_ids_and_actions() -> None:
    assert "no job with id" in cron_job("remove", job_id="nope")
    assert "no job with id" in cron_job("pause", job_id="nope")
    assert "no job with id" in cron_job("run_now", job_id="nope")
    assert "requires job_id" in cron_job("pause")
    assert "unknown action" in cron_job("explode")


def test_load_jobs_tolerates_bad_store() -> None:
    """A lenient read of a store whose legacy job file is damaged, or holds no job, is empty."""
    store = cron_agent._legacy_jobs_path()
    assert load_jobs() == []  # no row in the table, no file
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("not json", encoding="utf-8")
    assert load_jobs() == []
    store.write_text('{"a": 1}', encoding="utf-8")
    assert load_jobs() == []
    store.write_text('[{"no_id": true}, 42]', encoding="utf-8")
    assert load_jobs() == []


def test_writers_refuse_a_corrupt_store(tmp_path: Path) -> None:
    """A store whose legacy job file is not a JSON list is never changed.

    The jobs an earlier release kept in ``cron/jobs.json`` are the
    user's schedules until they are imported, and a damaged file is not
    imported: it stays byte for byte as it is, with none of it in the
    table.  ``load_jobs()`` reads such a store as ``[]`` for listing; a
    writer must not mistake that for an empty store and go on without
    the jobs of the file, so every change is refused and the table
    stays as it was too.
    """
    mine = _create(cron_job("create", name="mine", command="echo 1", schedule="every 1m"))
    in_table = _stored_jobs(tmp_path)
    assert [job["id"] for job in in_table] == [mine["id"]]
    store = cron_agent._legacy_jobs_path()
    theirs = {**in_table[0], "id": "theirs01", "name": "theirs"}
    damaged = json.dumps([theirs], indent=2)[:-5]  # truncated mid-JSON
    store.write_text(damaged, encoding="utf-8")
    error = cron_agent.apply_job_action(
        "create", "", name="new", schedule="every 1m", what="echo 2", kind="command",
    )
    assert "not a JSON list" in error and str(store) in error
    assert store.read_text(encoding="utf-8") == damaged and _stored_jobs(tmp_path) == in_table
    assert "not a JSON list" in cron_job(
        "create", name="new", command="echo 2", schedule="every 1m",
    )
    assert store.read_text(encoding="utf-8") == damaged and _stored_jobs(tmp_path) == in_table
    assert "not a JSON list" in cron_job("remove", job_id=mine["id"])
    cron_agent._execute_job(mine)  # the run happens; the record step is skipped
    assert store.read_text(encoding="utf-8") == damaged and _stored_jobs(tmp_path) == in_table
    assert tick(2_000_000_000.0) == 0  # a damaged store reads as []: nothing due, no save
    assert store.read_text(encoding="utf-8") == damaged and _stored_jobs(tmp_path) == in_table
    store.write_text('{"a": 1}', encoding="utf-8")
    created = cron_job("create", name="new", command="echo 2", schedule="every 1m")
    assert "not a JSON list" in created
    assert store.read_text(encoding="utf-8") == '{"a": 1}' and _stored_jobs(tmp_path) == in_table
    # A file that cannot be read (a directory in its place, wrong
    # permissions) is reported as unreadable, not as corrupt JSON.
    store.unlink()
    store.mkdir()
    created = cron_job("create", name="new", command="echo 2", schedule="every 1m")
    assert "cannot be read" in created and "not a JSON list" not in created
    assert store.is_dir() and load_jobs() == [] and _stored_jobs(tmp_path) == in_table
    # Once the user has repaired the file, its jobs join the table's and
    # the file is moved aside; with the file gone the store works again.
    store.rmdir()
    store.write_text(json.dumps([theirs]), encoding="utf-8")
    _create(cron_job("create", name="new", command="echo 2", schedule="every 1m"))
    assert [job["name"] for job in _stored_jobs(tmp_path)] == ["mine", "theirs", "new"]
    assert not store.exists()


def test_tick_runs_due_command_job(tmp_path: Path) -> None:
    job = _create(cron_job(
        "create", name="greeter", command="echo hello from cron",
        schedule="every 1m",
    ))
    now = 2_000_000_000.0
    _set_job_fields(job["id"], next_run_at=now - 5)
    assert tick(now) == 1
    stored = load_jobs()[0]
    assert stored["last_status"] == "ok"
    assert stored["last_summary"] == "hello from cron"
    assert stored["last_run_at"] == now
    assert stored["next_run_at"] == now + 60
    log = (tmp_path / "cron" / "output" / f"{job['id']}.md").read_text(encoding="utf-8")
    assert "hello from cron" in log and "greeter" in log


def test_tick_skips_not_due_and_disabled_jobs() -> None:
    job = _create(cron_job(
        "create", name="later", command="echo x", schedule="every 1h",
    ))
    assert tick() == 0  # not due yet
    _set_job_fields(job["id"], next_run_at=1.0, enabled=False)
    assert tick() == 0  # due but disabled


def test_tick_one_shot_disables_job(tmp_path: Path) -> None:
    job = _create(cron_job(
        "create", name="once", command="echo one shot ran", schedule="1h",
    ))
    assert job["one_shot"] is True
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2_000_000_000.0) == 1
    stored = load_jobs()[0]
    assert stored["enabled"] is False
    assert stored["next_run_at"] is None
    assert "one shot ran" in (
        tmp_path / "cron" / "output" / f"{job['id']}.md"
    ).read_text(encoding="utf-8")


def test_tick_after_downtime_skips_missed_repeating_runs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A scheduler starting a day late does not fire every missed job at once.

    This is what happened after ``install.sh`` restarted the kiss-web
    daemon: every daily job whose time had passed while the daemon was
    down ran together on the first tick.  Missed occurrences of
    repeating jobs are now skipped (rescheduled from now, like cron);
    a one-shot still runs late, once (``test_tick_one_shot_disables_job``
    ticks a one-shot two billion seconds late).
    """
    schedules = {"nightly": "0 5 * * *", "sync": "every 4h", "poll": "every 1m"}
    jobs = {
        name: _create(cron_job(
            "create", name=name, command=f"echo {name} ran", schedule=schedule,
        ))
        for name, schedule in schedules.items()
    }
    now = _ts(2026, 10, 4, 11, 12)
    for job in jobs.values():
        _set_job_fields(job["id"], next_run_at=now - 26 * 3600)
    with caplog.at_level("WARNING", logger="kiss.agents.sorcar.cron_agent"):
        assert tick(now) == 0
    for name, job in jobs.items():
        stored = next(j for j in load_jobs() if j["id"] == job["id"])
        assert stored["enabled"] is True
        assert stored["last_run_at"] is None, name
        assert stored["next_run_at"] == compute_next_run(schedules[name], now), name
        assert not (tmp_path / "cron" / "output" / f"{job['id']}.md").exists(), name
        assert f"skipping the run of {name!r}" in caplog.text
    assert "due 1 day, 2:00:00 ago, past the 0:10:00 grace window" in caplog.text
    # The jobs resume their normal cadence: only the minutely poll is due
    # a minute later, and it runs.
    assert tick(now + 60) == 1
    assert "poll ran" in (
        tmp_path / "cron" / "output" / f"{jobs['poll']['id']}.md"
    ).read_text(encoding="utf-8")


def test_tick_grace_window_boundary(tmp_path: Path) -> None:
    """A run late by at most the grace window still happens; one second more is missed."""
    late = _create(cron_job("create", name="late", command="echo late", schedule="every 1h"))
    missed = _create(cron_job(
        "create", name="missed", command="echo missed", schedule="every 1h",
    ))
    now = 2_000_000_000.0
    _set_job_fields(late["id"], next_run_at=now - cron_agent.MISSED_RUN_GRACE_SECONDS)
    _set_job_fields(missed["id"], next_run_at=now - cron_agent.MISSED_RUN_GRACE_SECONDS - 1)
    assert tick(now) == 1
    by_id = {job["id"]: job for job in load_jobs()}
    assert by_id[late["id"]]["last_status"] == "ok"
    assert by_id[late["id"]]["last_run_at"] == now
    assert by_id[missed["id"]]["last_run_at"] is None
    assert by_id[missed["id"]]["next_run_at"] == now + 3600
    assert not (tmp_path / "cron" / "output" / f"{missed['id']}.md").exists()


def test_missed_run_of_never_matching_cron_logs_never(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missed job whose expression has no future occurrence is logged as ``never``."""
    job = _create(cron_job("create", name="feb31", command="echo x", schedule="0 0 1 1 *"))
    now = 2_000_000_000.0
    _set_job_fields(job["id"], schedule="0 0 31 2 *", next_run_at=now - 86400)
    with caplog.at_level("WARNING", logger="kiss.agents.sorcar.cron_agent"):
        assert tick(now) == 0
    assert "next run at never" in caplog.text
    assert load_jobs()[0]["next_run_at"] is None


@pytest.mark.parametrize("fields", [
    {"next_run_at": float("-inf")},
    {"next_run_at": float("inf")},
    {"next_run_at": float("nan")},
    {"next_run_at": float("-inf"), "one_shot": True},
    {"next_run_at": float("nan"), "one_shot": True},
    {"id": ["bad"]},
    {"id": 7},
])
def test_a_job_no_tick_can_read_is_disabled_and_the_rest_run(fields: dict[str, Any]) -> None:
    """A time that is none, or an id that is no text, is malformed: not a tick-wide crash.

    json accepts ``NaN`` and ``Infinity``, and a job file edited by hand
    a list or a number as an id.  Such a job neither runs at once (a
    ``NaN`` passes for neither early nor late) nor stays enabled for
    ever, and the jobs stored after it run: the job ``"7"`` too, whose
    run lock the job ``7`` took, with both occurrences claimed.
    """
    bad = _create(cron_job("create", name="bad", command="echo bad", schedule="every 1h"))
    good = _create(cron_job("create", name="good", command="echo good", schedule="every 1h"))
    now = 2_000_000_000.0
    _set_job_fields(good["id"], next_run_at=now - 1, id="7")
    _set_job_fields(bad["id"], **{"next_run_at": now - 1, **fields})
    assert tick(now) == 1
    by_name = {job["name"]: job for job in load_jobs()}
    assert by_name["bad"]["enabled"] is False
    assert by_name["bad"]["last_summary"].startswith("disabled: malformed job:")
    assert by_name["good"]["last_summary"] == "good"
    assert tick(now + 3600) == 1, "the job that can be read goes on running"


def test_jobs_stored_under_one_id_are_told_apart_and_each_runs() -> None:
    """Two jobs a job file edited by hand left under one id are two jobs: each runs, once.

    The run lock, a run's outcome, pause and remove all take an id for
    one job, so the later job is listed under an id of its own, the same
    on every read.  A tick used to claim both occurrences, start one run
    (the other found the id's run lock taken) and record nothing for the
    job it had not started.  A new job's id is checked against the stored
    ones the same way; two random ids that collide cannot be produced
    here without replacing ``uuid``.
    """
    one = _create(cron_job("create", name="one", command="echo one", schedule="1h"))
    two = _create(cron_job("create", name="two", command="echo two", schedule="1h"))
    _set_job_fields(one["id"], next_run_at=100.0)
    _set_job_fields(two["id"], next_run_at=100.0, id=one["id"])
    ids = [job["id"] for job in load_jobs()]
    assert ids == [one["id"], f"{one['id']}-2"]
    assert tick(101.0) == 2
    assert [(job["id"], job["last_summary"], job["enabled"]) for job in load_jobs()] == [
        (ids[0], "one", False), (ids[1], "two", False),
    ]
    assert cron_agent.apply_job_action("remove", ids[1]) == ""
    assert [job["name"] for job in load_jobs()] == ["one"]


def test_silent_command_delivers_nothing(tmp_path: Path) -> None:
    job = _create(cron_job("create", name="quiet", command="true", schedule="every 1m"))
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    stored = load_jobs()[0]
    assert stored["last_status"] == "silent"
    assert stored["last_summary"] == ""
    assert not (tmp_path / "cron" / "output" / f"{job['id']}.md").exists()


def test_failing_command_reports_error(tmp_path: Path) -> None:
    job = _create(cron_job(
        "create", name="broken", command="echo boom >&2; exit 3",
        schedule="every 1m",
    ))
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    stored = load_jobs()[0]
    assert stored["last_status"] == "error"
    assert "exited 3" in stored["last_summary"]
    assert "boom" in stored["last_summary"]
    # Errors are still delivered (locally) so the user learns about them.
    log = (tmp_path / "cron" / "output" / f"{job['id']}.md").read_text(encoding="utf-8")
    assert "exited 3" in log


def test_run_now_ignores_schedule_state() -> None:
    job = _create(cron_job(
        "create", name="manual", command="echo manual run", schedule="every 1d",
    ))
    cron_job("pause", job_id=job["id"])
    reply = yaml.safe_load(cron_job("run_now", job_id=job["id"]))
    assert reply["ran"]["last_status"] == "ok"
    assert load_jobs()[0]["last_summary"] == "manual run"


def test_a_run_records_when_it_ended_and_the_task_the_daemon_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run's outcome carries when it was recorded and the daemon task of a prompt job.

    The Schedule panel links a job's last run to the chat of that task
    (``sidebar_panels.cron_jobs_report``).  A real dispatch against a
    local-WSS daemon stand-in that ends the task it is given.  A run
    that names no task (here the daemon is gone) takes the last run's
    away, and "run now" is no scheduled run: ``last_run_at`` stays.
    """
    daemon = _RecordingDaemon("finish")
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    job = _create(cron_job(
        "create", name="digest", prompt="say hi", schedule="every 1d", deliver="none",
    ))
    before = time.time()
    try:
        reply = yaml.safe_load(cron_job("run_now", job_id=job["id"]))
    finally:
        daemon.close()
    assert reply["ran"]["last_status"] == "ok"
    first = load_jobs()[0]
    assert first["last_task_id"] == "task-cascade-1"
    assert before <= first["last_finished_at"] <= time.time()
    assert first["last_run_at"] is None

    reply = yaml.safe_load(cron_job("run_now", job_id=job["id"]))
    assert reply["ran"]["last_status"] == "error"
    second = load_jobs()[0]
    assert second["last_task_id"] == ""
    assert second["last_finished_at"] >= first["last_finished_at"]


def _starve_the_start_of(
    job_id: str, held: Pause, limit: contextlib.ExitStack, frame_locals: dict[str, Any],
) -> bool:
    """``Pause`` matcher at ``_launch``: once *held* holds a run, *job_id*'s thread cannot start.

    No thread starts from then on, until *limit* is closed.  Bound with ``partial``.
    """
    if frame_locals["job"]["id"] == job_id:
        held.paused.wait(30)
        limit.enter_context(nproc_limit_lowered_to_one())
    return False


def test_a_tick_that_saves_a_failed_start_keeps_a_running_jobs_last_outcome_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While a job runs, the store shows its last run's status, time and task together.

    A tick whose due job cannot start saves its jobs once more, the
    record it launched a sibling's run with among them
    (``_launch_or_record``).  A run that noted its task on that record
    had the save store the last run's status and time with no task, or
    with the new run's.  Here the first of two due jobs is held as it
    delivers its result (an error that names no task: its daemon is
    gone) while the process can start no thread for the second.
    """
    if not thread_start_can_be_starved():
        pytest.skip("RLIMIT_NPROC cannot starve Thread.start on this host")
    daemon = _RecordingDaemon("finish")
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    running = _create(cron_job(
        "create", name="digest", prompt="say hi", schedule="every 1d", deliver="none",
    ))
    try:
        cron_job("run_now", job_id=running["id"])
    finally:
        daemon.close()
    unstarted = _create(cron_job("create", name="b", command="echo b", schedule="every 1d"))
    _set_job_fields(running["id"], next_run_at=1.0)
    _set_job_fields(unstarted["id"], next_run_at=1.0)
    last = load_jobs()[0]
    assert (last["last_status"], last["last_task_id"]) == ("ok", "task-cascade-1")
    held = Pause(cron_agent._deliver.__code__, any_call)
    with contextlib.ExitStack() as limit, Pauses(held, Pause(
        cron_agent._launch.__code__, partial(_starve_the_start_of, unstarted["id"], held, limit),
    )):
        assert tick(2.0, wait=False) == 1
        limit.close()
        assert held.paused.is_set(), "the run never got as far as its delivery"
        meanwhile, failed = load_jobs()
    assert failed["last_summary"].startswith("could not start: RuntimeError:"), failed
    outcome = ("last_status", "last_finished_at", "last_task_id")
    assert [meanwhile[key] for key in outcome] == [last[key] for key in outcome]
    ended = _wait_for_run(running["id"])
    assert (ended["last_status"], ended["last_task_id"]) == ("error", "")


def test_tick_disables_malformed_job_and_runs_the_rest() -> None:
    bad = _create(cron_job("create", name="bad", command="echo no", schedule="every 1m"))
    good = _create(cron_job("create", name="good", command="echo yes", schedule="every 1m"))
    _set_job_fields(bad["id"], next_run_at="not-a-number")
    _set_job_fields(good["id"], next_run_at=1.0)
    started = time.time()
    assert tick(2.0) == 1
    by_id = {job["id"]: job for job in load_jobs()}
    assert by_id[bad["id"]]["enabled"] is False
    assert by_id[bad["id"]]["last_status"] == "error"
    assert "malformed" in by_id[bad["id"]]["last_summary"]
    assert by_id[good["id"]]["last_summary"] == "yes"
    # Both outcomes are stamped with the clock's time, not the tick's,
    # and neither names a task of the daemon: a command job has none.
    for job in by_id.values():
        assert started <= job["last_finished_at"] <= time.time()
        assert job["last_task_id"] == ""
    # The listing still shows every job, a time it cannot render as
    # stored: the malformed one, and a next run past the calendar's end.
    far = _create(cron_job("create", name="far", command="echo far", schedule="every 3000000d"))
    listed = {job["id"]: job for job in yaml.safe_load(cron_job("list"))["jobs"]}
    assert listed[bad["id"]]["next_run_at"] == "not-a-number"
    assert listed[far["id"]]["next_run_at"] == far["next_run_at"] > time.time()
    assert listed[good["id"]]["next_run_at"] == cron_agent.format_schedule_time(
        by_id[good["id"]]["next_run_at"],
    )


def test_tick_skips_when_lock_held() -> None:
    job = _create(cron_job("create", name="locked", command="echo x", schedule="every 1m"))
    _set_job_fields(job["id"], next_run_at=1.0)
    with cron_agent._jobs_lock(blocking=True):
        assert tick(2.0) == 0
    assert tick(2.0) == 1


def test_prompt_job_runs_the_cron_prompt_sea(
    tmp_path: Path, prompt_daemon: _AnsweringDaemon,
) -> None:
    """A prompt job is launched as the bundled ``cron_prompt_sea.py`` through ``run_agent``.

    The job's prompt (preamble-prefixed) is the task, and its model,
    work directory and git flags travel as the tool's arguments and
    ``options`` — nothing is written to disk.  No budget and no time
    limit travel (a ``max_budget`` or ``timeout`` an older version
    stored on the job is not read): the run gets the default budget of
    Settings and runs until it ends.  The run goes through the real
    daemon client to a daemon stand-in, and the SEA its ``run`` command
    names is then applied with the daemon's own loader to read the
    effective run settings: the classifier stays on.
    """
    from kiss.agents.sorcar.sea_apply import apply_sea

    prompt_daemon.result = ("hello", True)
    work_dir = tmp_path / "run"
    work_dir.mkdir()
    job = {
        "id": "abcd1234", "name": "greeter", "prompt": "say 'hi'\n",
        "model_name": "some-model", "max_budget": 1.5, "timeout": 900.0,
    }
    status, text = cron_agent._run_prompt_job(job, work_dir, work_dir)
    assert (status, text) == ("ok", "hello")
    assert not list(work_dir.iterdir())
    sent = prompt_daemon.runs[0]
    assert sent["seaPath"] == str(cron_agent.PROMPT_SEA_PATH)
    assert sent["prompt"].startswith(cron_agent.PROMPT_PREAMBLE + "# Run context\n- Now: ")
    assert sent["prompt"].endswith("itself: do not write a log.\n\nsay 'hi'\n")
    assert sent["model"] == "some-model"
    assert sent["maxBudget"] is None
    assert sent["workDir"] == str(work_dir)
    assert sent["timeout"] is None
    # Top-level task: no parent, so no reviewer sub-tree marking.
    assert sent["parentTaskId"] == ""
    cmd: dict[str, object] = {
        "seaPath": sent["seaPath"], "prompt": sent["prompt"], "classifyTasks": None,
    }
    assert apply_sea(cmd) == set()
    assert str(cmd["prompt"]).endswith("\n\nsay 'hi'\n")
    assert cmd["classifyTasks"] is None


def test_slash_command_prompt_job_runs_that_sea(
    tmp_path: Path, prompt_daemon: _AnsweringDaemon,
) -> None:
    """A prompt that is a slash command (``/recommendations now``) runs that SEA directly.

    The SEA named is the command's own file (not ``cron_prompt_sea.py``),
    the task is the preamble plus the trailing text, and the classifier
    is left to the SEA, as it is for the generic prompt SEA; a bare
    ``/recommendations`` (no text) runs that SEA too, on the preamble
    alone, since the SEA's ``prompt()`` ignores the task text.
    """
    from kiss.agents.seas.recommendations import recommendations_sea

    prompt_daemon.result = ("<ul><li>five</li></ul>", True)
    runs = prompt_daemon.runs
    work_dir = tmp_path / "run"
    work_dir.mkdir()
    job = {"id": "abcd1234", "name": "Recommendations", "prompt": "/recommendations now"}
    status, text = cron_agent._run_prompt_job(job, work_dir, work_dir)
    assert (status, text) == ("ok", "<ul><li>five</li></ul>")
    sent = runs[0]
    assert sent["seaPath"] == str(Path(recommendations_sea.__file__).resolve())
    assert sent["prompt"].startswith(cron_agent.PROMPT_PREAMBLE + "# Run context")
    assert sent["prompt"].endswith("\n\nnow")
    assert sent["classifyTasks"] is None
    assert sent["workDir"] == str(work_dir)
    assert sent["parentTaskId"] == ""

    job["prompt"] = "/recommendations"
    cron_agent._run_prompt_job(job, work_dir, work_dir)
    assert runs[1]["seaPath"] == str(Path(recommendations_sea.__file__).resolve())
    assert runs[1]["prompt"].endswith("do not write a log.\n\n")
    assert runs[1]["classifyTasks"] is None
    # A prompt that names no command still runs the generic prompt SEA.
    job["prompt"] = "list my open pull requests"
    cron_agent._run_prompt_job(job, work_dir, work_dir)
    assert runs[2]["seaPath"] == str(cron_agent.PROMPT_SEA_PATH)
    assert runs[2]["prompt"].endswith("\n\nlist my open pull requests")
    assert runs[2]["classifyTasks"] is None


def test_prompt_job_defaults_and_silent_result(
    tmp_path: Path, prompt_daemon: _AnsweringDaemon,
) -> None:
    """A job that names no model leaves the default of Settings in force; [SILENT] is silent."""
    prompt_daemon.result = ("[SILENT]", True)
    work_dir = tmp_path / "run"
    work_dir.mkdir()
    job = {"id": "abcd1234", "prompt": "say hi"}
    assert cron_agent._run_prompt_job(job, work_dir, work_dir) == ("silent", None)
    assert prompt_daemon.runs[0]["maxBudget"] is None
    assert prompt_daemon.runs[0]["model"] == ""


def test_prompt_job_text_survives_adversarial_text(
    tmp_path: Path, prompt_daemon: _AnsweringDaemon,
) -> None:
    """Quotes, triple quotes, backslashes and unicode in job fields round-trip."""
    name = 'bad """ name ' + "''' with \\ backslash"
    prompt = 'line1\n"""\n' + "'''\n\\n ünïcode \x00 {braces} #comment"
    job = {"id": "abcd1234", "name": name, "prompt": prompt, "model_name": name}
    assert cron_agent._run_prompt_job(job, tmp_path, tmp_path) == ("ok", "done")
    sent = prompt_daemon.runs[0]
    assert sent["prompt"].startswith(cron_agent.PROMPT_PREAMBLE + "# Run context")
    assert sent["prompt"].endswith("\n\n" + prompt)
    assert sent["model"] == name


def test_prompt_job_marker_in_endpoint_path_is_not_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the exact unconfirmed-stop reply is treated as a timeout.

    A connection error naming an endpoint file whose path happens to
    contain the unconfirmed-stop wording must stay an ordinary error
    (scratch directory removed), not be mistaken for a possibly live task.
    """
    endpoint = tmp_path / "MAY STILL BE RUNNING" / "no.json"
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(endpoint))
    work_dir = tmp_path / "run"
    work_dir.mkdir()
    job = {"id": "abcd1234", "name": "hi", "prompt": "say hi"}
    status, text = cron_agent._run_prompt_job(job, work_dir, work_dir)
    assert status == "error"
    assert text is not None and str(endpoint) in text


def test_prompt_job_failure_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    # With no reachable kiss-web daemon (the isolated KISS_HOME contains
    # no sorcar-local.json endpoint file), the run_agent dispatch of the
    # job's SEA fails and _execute_job records the error end-to-end.
    monkeypatch.delenv("KISS_SORCAR_LOCAL", raising=False)
    job = _create(cron_job(
        "create", name="llm", prompt="say hi", schedule="every 1m",
        deliver="none",
    ))
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    stored = load_jobs()[0]
    assert stored["last_status"] == "error"
    # The error explains what is missing (the endpoint file) and the
    # remedy (start kiss-web) instead of a bare traceback.
    assert "Cannot connect to the sorcar daemon" in stored["last_summary"]
    assert "no endpoint file at" in stored["last_summary"]
    assert "kiss-web" in stored["last_summary"]


def test_cli_usage_exits_without_args(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setattr(sys, "argv", ["kiss-cron"])
    with pytest.raises(SystemExit):
        main()
    assert "usage: kiss-cron" in capsys.readouterr().out


def test_cli_create_list_tick_manage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    out = _run_cli(
        monkeypatch, capsys, "--create", "cli job", "--schedule", "every 1m",
        "--command", "echo from cli",
    )
    job_id = str(yaml.safe_load(out)["created"]["id"])
    assert "cli job" in _run_cli(monkeypatch, capsys, "--list")
    _set_job_fields(job_id, next_run_at=time.time() - 1)
    assert "ran 1 job(s)" in _run_cli(monkeypatch, capsys, "--tick")
    assert "ran:" in _run_cli(monkeypatch, capsys, "--run", job_id)
    assert load_jobs()[0]["last_summary"] == "from cli"
    assert "pause" in _run_cli(monkeypatch, capsys, "--pause", job_id)
    assert "resume" in _run_cli(monkeypatch, capsys, "--resume", job_id)
    assert "remove" in _run_cli(monkeypatch, capsys, "--remove", job_id)
    assert load_jobs() == []


@pytest.mark.parametrize("interval", ["0", "-5", "nan", "inf", "1e300", "soon"])
def test_an_interval_that_is_no_pause_is_refused(
    interval: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    """An interval of 0 or less made the scheduler loop hot; nan, inf or one above
    ``threading.TIMEOUT_MAX`` killed it at its first wait.

    The CLI is run without ``--daemon``: a regression then prints "Nothing to
    do" instead of running the scheduler forever.
    """
    monkeypatch.setattr(sys, "argv", ["kiss-cron", "--interval", interval])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 2
    assert "--interval" in capsys.readouterr().err
    if interval != "soon":
        with pytest.raises(ValueError, match="interval"):
            cron_agent.run_scheduler(threading.Event(), float(interval))
        with pytest.raises(ValueError, match="interval"):
            cron_agent.start_scheduler_thread(float(interval))
        assert _cron_thread() is None


def test_cli_nothing_to_do(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setattr(sys, "argv", ["kiss-cron", "--interval", "5"])
    with pytest.raises(SystemExit):
        main()
    assert "Nothing to do" in capsys.readouterr().out


def test_agent_script_getters(tmp_path: Path) -> None:
    """The SEA contract used by ``run_agent(agent="cron", ...)``.

    The SEA is a ``ChannelSea`` in ``~/.kiss/cron/work``,
    so the resolved settings (what the dispatcher and the daemon read)
    turn the git lifecycle, classification and inheritance off; the
    cron guidance reaches the session through ``system_prompt()``
    (the daemon applies it as the run's system-prompt hook), not the task.
    """
    from kiss.agents.sorcar.sea_apply import CHANNEL_PREAMBLE, apply_sea
    from kiss.agents.sorcar.sea_commands import sea_settings

    work_dir = cron_agent.cron_work_dir()
    assert work_dir == str(tmp_path / "cron" / "work")
    assert Path(work_dir).is_dir()
    sea = cron_agent.CronAgentSea()
    assert isinstance(sea, ChannelSea)
    assert sea.settings({}) == {"work_dir": work_dir}
    resolved = sea_settings(Path(cron_agent.__file__))
    # A channel is a worker whose worker keys and work_dir are locked
    # (CHANNEL_BEHAVIOURS "worker"): a call cannot give cron a worktree.
    assert resolved == {
        **WORKER_DEFAULTS,
        "work_dir": work_dir, "locked": sorted({"work_dir", *WORKER_DEFAULTS}),
    }
    assert "kind" not in resolved and "channel" not in resolved
    assert resolved["auto_classify"] is False
    assert sea.system_prompt("BASE") == "BASE\n\n" + cron_agent.CRON_DISPATCH_PREAMBLE
    assert "cron_job" in cron_agent.CRON_DISPATCH_PREAMBLE
    assert [tool.__name__ for tool in sea.tools([])] == ["cron_job", "gateway_command"]
    # Applied by the daemon: the channel preamble (named after the script)
    # lands on the system prompt suffix after the caller's own text, the
    # cron guidance is the system-prompt hook the run applies to the
    # assembled prompt, the tools hook adds the cron tools to the run's
    # built-ins; the task prompt is untouched.
    cmd: dict[str, Any] = {
        "seaPath": cron_agent.__file__, "prompt": "schedule it",
        "appendToSystemPrompt": "CALLER",
    }
    overridden = apply_sea(cmd)
    # The hooks are always staged, so only settings fields are reported.
    assert {"appendToSystemPrompt", "workDir", "classifyTasks"} <= overridden
    assert not {"systemPromptHook", "toolsHook", "prompt"} & overridden
    assert cmd["prompt"] == "schedule it"
    assert cmd["workDir"] == work_dir
    assert cmd["classifyTasks"] is False
    assert cmd["appendToSystemPrompt"] == (
        "CALLER\n\n" + CHANNEL_PREAMBLE.format(name="cron_agent")
    )
    assert cmd["systemPromptHook"]("ASSEMBLED") == (
        "ASSEMBLED\n\n" + cron_agent.CRON_DISPATCH_PREAMBLE
    )
    assert [tool.__name__ for tool in cmd["toolsHook"]([print])] == [
        "print", "cron_job", "gateway_command",
    ]


def test_store_is_one_json_row_per_job(tmp_path: Path) -> None:
    """Each job is a row of the ``cron`` table: its id, and the whole record as a JSON object."""
    job = _create(cron_job("create", name="a", command="echo 1", schedule="every 1m"))
    with contextlib.closing(sqlite3.connect(tmp_path / "history.db")) as db:
        rows = db.execute("SELECT id, job FROM cron").fetchall()
    assert [row[0] for row in rows] == [job["id"]]
    assert json.loads(rows[0][1]) == load_jobs()[0] and load_jobs()[0]["name"] == "a"


def test_silence_tokens() -> None:
    assert cron_agent._is_silent("[SILENT]")
    assert cron_agent._is_silent("<p>[SILENT]</p>\n")
    assert cron_agent._is_silent("NO_REPLY")
    assert not cron_agent._is_silent("all good")


def test_run_scheduler_returns_when_stop_event_preset() -> None:
    stop_event = threading.Event()
    stop_event.set()
    cron_agent.run_scheduler(stop_event, interval=0.01)  # returns immediately


def test_run_now_uses_daemon_endpoint_file(tmp_path: Path) -> None:
    # A scheduler started for a daemon with a custom endpoint file
    # records that file as the module default, so run_now prompt jobs
    # target that daemon instead of $KISS_HOME/sorcar-local.json.
    custom_endpoint = tmp_path / "custom-daemon.json"
    stop_event = start_scheduler_thread(
        interval=999.0, endpoint_file=str(custom_endpoint),
    )
    try:
        job = _create(cron_job(
            "create", name="llm", prompt="say hi", schedule="every 1h",
            deliver="none",
        ))
        reply = yaml.safe_load(cron_job("run_now", job_id=job["id"]))
        assert reply["ran"]["last_status"] == "error"
        assert "custom-daemon.json" in load_jobs()[0]["last_summary"]
    finally:
        _stop_scheduler(stop_event)


def test_scheduler_thread_runs_due_jobs_and_stops() -> None:
    job = _create(cron_job(
        "create", name="sched", command="echo scheduled", schedule="every 1h",
    ))
    _set_job_fields(job["id"], next_run_at=time.time() - 1)
    stop_event = start_scheduler_thread(interval=0.05)
    try:
        deadline = time.time() + 10
        while time.time() < deadline and load_jobs()[0]["last_status"] != "ok":
            time.sleep(0.05)
    finally:
        _stop_scheduler(stop_event)
    assert load_jobs()[0]["last_summary"] == "scheduled"


def _tick_failures(caplog: pytest.LogCaptureFixture) -> int:
    """Return how many "Scheduler tick failed" records *caplog* holds."""
    return sum(r.getMessage().startswith("Scheduler tick failed") for r in caplog.records)


def test_scheduler_thread_survives_tick_failure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    # A cron state path that cannot be a directory makes every tick
    # raise; the loop must log and keep going instead of dying.
    (tmp_path / "cron").write_text("not a directory", encoding="utf-8")
    caplog.set_level("ERROR", logger=cron_agent.__name__)
    stop_event = start_scheduler_thread(interval=0.02)
    try:
        # it failed, and ticked again
        assert wait_for(lambda: _tick_failures(caplog) >= 2)
        assert stop_event.thread.is_alive()
    finally:
        _stop_scheduler(stop_event)


def test_until_delivered_job_disables_itself_after_first_news(tmp_path: Path) -> None:
    """A "notify me when ..." poll stops after its first non-silent delivery."""
    flag = tmp_path / "released"
    job = _create(cron_job(
        "create", name="release poll", schedule="every 1m",
        command=f"test -f {flag.as_posix()} && echo 'released!'", until_delivered=True,
    ))
    assert job["until_delivered"] is True
    _set_job_fields(job["id"], next_run_at=1.0)
    # Nothing to report yet (the command fails/exits 1 → error status, not
    # a delivery); an error is recorded but does not retire the job.
    assert tick(2.0) == 1
    stored = load_jobs()[0]
    assert stored["enabled"] is True and stored["last_status"] == "error"
    _set_job_fields(job["id"], next_run_at=1.0)
    flag.write_text("yes")
    assert tick(3.0) == 1
    stored = load_jobs()[0]
    assert stored["last_status"] == "ok" and stored["last_summary"] == "released!"
    assert stored["enabled"] is False and stored["next_run_at"] is None
    assert tick(4.0) == 0


def test_repeating_job_without_until_delivered_keeps_running() -> None:
    job = _create(cron_job(
        "create", name="heartbeat", schedule="every 1m", command="echo beat",
    ))
    assert job["until_delivered"] is False
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    stored = load_jobs()[0]
    assert stored["enabled"] is True and stored["next_run_at"] is not None


def test_prompt_sea_carries_job_work_dir(
    tmp_path: Path, prompt_daemon: _AnsweringDaemon,
) -> None:
    """A job with a work_dir runs there, without a time limit.

    This is the shape of a "run the tests in my repo nightly" job: the
    ``work_dir`` option names the project instead of the scratch
    directory, and no bound travels with the run: the scheduler waits
    until it ends.
    """
    project = tmp_path / "project"
    project.mkdir()
    job = _create(cron_job(
        "create", name="nightly", prompt="run the tests", schedule="every 1d",
        model_name="some-model", work_dir=str(project),
    ))
    assert job["work_dir"] == str(project.resolve())
    assert "timeout" not in job
    # The full run path: _execute_job derives the run directory from
    # the stored job and hands it to the dispatch.
    cron_agent._execute_job(load_jobs()[0])
    ran = load_jobs()[0]
    assert (ran["last_status"], ran["last_summary"]) == ("ok", "done")
    sent = prompt_daemon.runs[0]
    assert sent["seaPath"] == str(cron_agent.PROMPT_SEA_PATH)
    assert sent["timeout"] is None
    assert sent["workDir"] == str(project.resolve())
    assert sent["classifyTasks"] is None  # the daemon's classifier decides, as for a chat task
    assert sent["model"] == "some-model"


def test_create_validates_work_dir_and_timeout(tmp_path: Path) -> None:
    """Bad work_dir/timeout values are refused."""
    def create(**fields: object) -> dict:
        return dict(yaml.safe_load(cron_job(
            "create", name="x", schedule="every 5m", **fields,  # type: ignore[arg-type]
        )))

    assert "not a directory" in create(prompt="p", work_dir=str(tmp_path / "no"))["error"]
    # Nor is a path that cannot even be looked up: an unknown user's
    # home, a NUL in the name, a name longer than the file system takes.
    for unusable in ("~no-such-user-zz/x", "bad\0dir", "a" * 5000):
        assert "not a directory" in create(prompt="p", work_dir=unusable)["error"]
    assert "not a number" in create(prompt="p", timeout="soon")["error"]
    for bad in ("-5", "nan", "inf"):
        assert "must be a finite number of at least 0" in create(prompt="p", timeout=bad)["error"]
    # A time limit is a command job's: a prompt job runs until it ends.
    assert create(prompt="p", timeout="60")["error"] == (
        "timeout is a command job's: a prompt job has no time limit"
    )
    assert load_jobs() == []
    # Without the new fields a job stores the defaults and lists none of them.
    job = create(prompt="p")["created"]
    assert not any(key in job for key in ("work_dir", "timeout"))
    stored = load_jobs()[0]
    assert (stored["work_dir"], stored["timeout"]) == ("", 0.0)
    assert "max_budget" not in stored
    assert load_jobs() == [stored]
    # A command job keeps its timeout and lists it.
    assert create(command="true", timeout="1800")["created"]["timeout"] == 1800.0
    # A prompt job an older version stored with a budget and a timeout
    # lists neither: no run reads them.
    _set_job_fields(stored["id"], max_budget=30.0, timeout=7800.0)
    listed = {j["id"]: j for j in yaml.safe_load(cron_job("list"))["jobs"]}[stored["id"]]
    assert "timeout" not in listed and "max_budget" not in listed
    # "0" is no value at all: such a prompt job is created, with no time limit.
    assert "timeout" not in create(prompt="q", timeout="0")["created"]


def test_command_job_honours_work_dir_and_timeout(tmp_path: Path) -> None:
    """A command job runs in its work_dir and is stopped after its own timeout."""
    project = tmp_path / "project"
    project.mkdir()
    # The command prints its cwd through Python, not the shell's ``pwd``:
    # on Windows the job runs under Git bash, whose ``pwd`` reports the
    # MSYS translation (``/tmp/...``) of the native ``C:\...`` work dir.
    python = Path(sys.executable).as_posix()
    job = _create(cron_job(
        "create", name="pwd", schedule="every 1m", work_dir=str(project),
        command=f'"{python}" -c "import os; print(os.getcwd())"',
    ))
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    assert Path(load_jobs()[0]["last_summary"]).resolve() == project.resolve()
    # The command sees the daemon's state directory, so a script it runs
    # with another interpreter reads the same files as the daemon does.
    home_job = _create(cron_job(
        "create", name="home", schedule="every 1m",
        command=f'"{python}" -c "import os; print(os.environ[\'KISS_HOME\'])"',
    ))
    _set_job_fields(home_job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    stored_home = {j["id"]: j for j in load_jobs()}[home_job["id"]]
    assert Path(stored_home["last_summary"]).resolve() == kiss_home().resolve()
    slow = _create(cron_job(
        "create", name="slow", command="sleep 30", schedule="every 1m",
        timeout="0.5",
    ))
    _set_job_fields(slow["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    stored = {j["id"]: j for j in load_jobs()}[slow["id"]]
    assert stored["last_status"] == "error"
    assert "command timed out after 0.5s" in stored["last_summary"]
    # A stored timeout no create accepts (json reads ``Infinity`` and ``NaN``)
    # bounds no command: the run is refused before anything is started.
    for timeout in (float("inf"), "nan", -1):
        _set_job_fields(slow["id"], next_run_at=1.0, timeout=timeout, command="echo unbounded")
        assert tick(2.0) == 1
        stored = {j["id"]: j for j in load_jobs()}[slow["id"]]
        assert stored["last_status"] == "error"
        assert "must be a finite number of at least 0" in stored["last_summary"]


def test_a_commands_output_waits_outside_memory_until_it_is_used(tmp_path: Path) -> None:
    """What a command writes is spooled; the stderr of one that succeeds is never read.

    The output was collected in memory, joined and decoded: three copies
    of a log that nothing reads when the command succeeds.  A command
    that fails still reports all it wrote, decoded and with the newlines
    of text mode, and one stopped by its timeout while it writes leaves
    nothing behind.
    """
    python = Path(sys.executable).as_posix()

    def run(code: str, timeout: float = 60.0) -> tuple[str, str | None]:
        job = {"command": f'"{python}" -c "{code}"'}
        return cron_agent._run_command_job(job, tmp_path, timeout)

    assert run("print(1)") == ("ok", "1")  # the imports of a first run are not the log's
    # The growth over this run alone: a session that is already tracing
    # (``-X tracemalloc``) keeps its own peak out of it, and goes on.
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        held = tracemalloc.get_traced_memory()[0]
        outcome = run("import sys; sys.stderr.write('e' * (8 << 20))")
        peak = tracemalloc.get_traced_memory()[1] - held
    finally:
        if not tracing:
            tracemalloc.stop()
    assert outcome == ("silent", None)
    if sys.platform != "win32":  # Windows has no selector for pipes: ``communicate`` holds it all
        assert peak < 4 << 20, f"{peak} bytes held for 8 MiB of stderr nobody reads"
    # Bytes, not text: a text stream of the child on Windows would write ``\r\r\n``.
    both = (
        "import sys; sys.stdout.buffer.write(b'o' * 3000000 + b'\\r\\nend\\n');"
        " sys.stderr.buffer.write(b'\\xc3\\xa9' * 3000000)"
    )
    assert run(f"{both}; sys.exit(3)") == (
        "error", "command exited 3: " + "o" * 3000000 + "\nend\n" + "é" * 3000000,
    )
    endless = "import sys, itertools; [sys.stderr.write('e' * 1000) for _ in itertools.count()]"
    assert run(endless, 0.5) == ("error", "command timed out after 0.5s")


def test_a_command_reaches_its_shell_as_it_was_written(tmp_path: Path) -> None:
    """A command's backslashes and its length are the shell's to read.

    As an argument of Git bash on Windows a command lost one backslash
    of every two and all that followed its 8,186th character: a script's
    ``'C:\\\\Users'`` became the ``\\U`` escape of a Python that then
    failed, and the job with it.
    """
    command = "printf '%s\\n' 'C:\\\\Users\\\\x' " + "y" * 9000
    assert cron_agent._run_command_job({"command": command}, tmp_path, 60.0) == (
        "ok", "C:\\\\Users\\\\x\n" + "y" * 9000,
    )


def test_same_prompt_in_another_work_dir_is_not_a_duplicate(tmp_path: Path) -> None:
    """The same prompt scheduled for two projects is two jobs, not a duplicate."""
    def create(work_dir: Path) -> str:
        return cron_job(
            "create", name="tests", prompt="run the tests", schedule="every 1d",
            work_dir=str(work_dir),
        )

    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    _create(create(first))
    _create(create(second))
    assert "duplicate" in yaml.safe_load(create(second))["error"]
    assert len(load_jobs()) == 2


class _IgnoresStopDaemon(_FakeDaemon):
    """A daemon stand-in whose task names its ``task_history`` row and never answers a stop.

    Each run gets ``status running=true`` and a ``task_settings`` event
    naming the next of *task_ids* (a real run's first events); every
    command after that is recorded and ignored, so a stop is never
    confirmed and the task may still be running.  :attr:`named` is set
    once the task is named; a client still connected a minute after that
    is dropped, so a test that never stops its run fails instead of hanging.
    """

    def __init__(self, task_ids: list[str]) -> None:
        self.task_ids = task_ids
        self.runs = 0
        self.named = threading.Event()
        super().__init__()

    def _handle(self, ws: ServerConnection, tab_id: str) -> None:
        task_id = self.task_ids[self.runs]
        self.runs += 1
        self._send(ws, {"type": "status", "running": True, "tabId": tab_id})
        self._send(ws, {
            "type": "task_settings", "tabId": tab_id, "taskId": task_id, "settings": {},
        })
        # Started through the close() fence, before the waiter can tear the daemon down.
        self._start_timer(threading.Timer(60, ws.close))
        self.named.set()
        while True:
            cmd = self._recv(ws)
            if cmd is None:
                return
            self.commands.append(cmd)


def _stop_once_the_task_is_named(frame: FrameType, event: str, arg: Any) -> Any:
    """Trace function: the caller's Stop once ``daemon_client.run`` knows the task's row id."""
    from kiss.agents.sorcar import daemon_client

    if frame.f_code is not daemon_client.run.__code__:
        return None
    if event == "line" and getattr(frame.f_locals.get("seen"), "task_id", None):
        sys.settrace(None)
        raise KeyboardInterrupt
    return _stop_once_the_task_is_named


@pytest.mark.parametrize("cli", [False, True], ids=["tool", "cli"])
def test_an_interrupted_in_chat_run_keeps_its_task_as_the_jobs_claim(
    cli: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    """B/S3-F1: a Stop of an in-chat run leaves the task it did not see end as the job's claim.

    ``daemon_client.run`` answers the Stop with a stop it does not wait
    for (never confirmed here).  Before, the interruption passed through
    ``_run_in_chat_job``: no outcome, no claim, and the next tick or
    "run now" started the job again beside its running task.  The run
    has no time limit, so a Stop is the one thing that ends its wait
    while the task runs.
    """
    from kiss.agents.sorcar import persistence

    first, _ = persistence._add_task("say good morning", "")
    daemon = _IgnoresStopDaemon([first])
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    try:
        job = _create(cron_job(
            "create", name="morning", prompt="say good morning", schedule="every 1m",
            in_chat=True,
        ))
        previous_trace = sys.gettrace()
        sys.settrace(_stop_once_the_task_is_named)
        try:
            if cli:
                _run_cli(monkeypatch, capsys, "--run", job["id"])
            else:
                cron_job("run_now", job_id=job["id"])
        except KeyboardInterrupt:
            pytest.fail("the Stop passed through the run: no outcome and no claim recorded")
        finally:
            sys.settrace(previous_trace)
        assert daemon.wait_for_command("stop")
        stored = load_jobs()[0]
        assert stored["last_status"] == "error"
        assert "MAY STILL BE RUNNING" in stored["last_summary"]
        assert stored["running_task_id"] == first
        _set_job_fields(job["id"], next_run_at=1.0)
        assert tick(2.0) == 0
        assert cron_agent.running_job_ids() == set()
        refused = cron_agent.start_job((stored_jobs := load_jobs())[0], stored_jobs)
        assert first in refused and "may still be running" in refused
        refused = yaml.safe_load(cron_job("run_now", job_id=job["id"]))["error"]
        assert first in refused and "may still be running" in refused
        assert daemon.runs == 1
        # the stop took effect after all: the row's end frees the job
        persistence._save_task_extra({"endTs": int(time.time() * 1000)}, first)
        assert cron_agent._claimed_task_id(load_jobs()[0], cron_agent._live_claims()) == ""
    finally:
        daemon.close()


class _NamesThenDropsDaemon(_FakeDaemon):
    """A daemon stand-in that names the run's task row, then loses the run for good.

    The run's connection gets ``status running=true`` and a
    ``task_settings`` event naming the next of *task_ids* (a real run's
    first events) and is then closed.  The client's reconnect (its
    ``resumeSession``) is answered with a bare ``replayDone``: the
    daemon neither re-attached the task as running nor replayed a
    result, so the client reports the connection lost, naming the task
    that may still be running.
    """

    def __init__(self, task_ids: list[str]) -> None:
        self.task_ids = task_ids
        self.runs = 0
        super().__init__()

    def _serve(self, ws: ServerConnection) -> None:
        auth = self._recv(ws)
        if auth is None or auth.get("type") != "auth":
            return
        self._send(ws, {"type": "auth_ok", "local": auth.get("token") == _TOKEN})
        cmd = self._recv(ws)
        if cmd is None:
            return
        self.commands.append(cmd)
        tab_id = cmd.get("tabId", "")
        if cmd.get("type") == "resumeSession":
            self._send(ws, {"type": "replayDone", "tabId": tab_id, "replayId": cmd["replayId"]})
            while self._recv(ws) is not None:  # until the client hangs up
                pass
            return
        task_id = self.task_ids[self.runs]
        self.runs += 1
        self._send(ws, {"type": "status", "running": True, "tabId": tab_id})
        self._send(ws, {
            "type": "task_settings", "tabId": tab_id, "taskId": task_id, "settings": {},
        })
        # Returning closes the connection under the running task.


def test_a_lost_connection_claims_the_job_for_the_named_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run whose daemon connection fails claims the job for the task the daemon named.

    The daemon stand-in names the run's task row, then drops the run:
    the dispatch ends with the connection-lost error (no detached job
    to collect), carrying the task's row id.  Only the SEA lives in the
    scratch directory; the possibly still running task works in the
    job's ``work_dir``, so that is the directory the error names, with
    the kept scratch directory beside it.  The id is the job's claim:
    the next due tick launches nothing and "run now" refuses while the
    row is unfinished, so the job never runs twice over its own task;
    once the row ends the job runs again and the new run's task
    replaces the claim.
    """
    from kiss.agents.sorcar import persistence

    task_id, _ = persistence._add_task("say hi", "")
    second, _ = persistence._add_task("say hi", "")
    daemon = _NamesThenDropsDaemon([task_id, second])
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    project = tmp_path / "project"
    project.mkdir()
    try:
        job = _create(cron_job(
            "create", name="dropped", prompt="say hi", schedule="every 1m",
            work_dir=str(project),
        ))
        _set_job_fields(job["id"], next_run_at=1.0)
        assert tick(2.0) == 1
        stored = load_jobs()[0]
        assert stored["last_status"] == "error"
        assert "MAY STILL BE RUNNING" in stored["last_summary"]
        assert f"running in {project.resolve()}" in stored["last_summary"]
        kept = [p for p in (tmp_path / "cron" / "runs").iterdir() if p.is_dir()]
        assert len(kept) == 1
        assert f"scratch directory {kept[0]}" in stored["last_summary"]
        assert stored["running_task_id"] == task_id
        assert [c["type"] for c in daemon.commands] == ["run", "resumeSession"]
        _set_job_fields(job["id"], next_run_at=2.5)
        assert tick(3.0) == 0
        assert daemon.runs == 1 and load_jobs()[0]["last_run_at"] == 2.0
        refused = cron_agent.start_job((stored_jobs := load_jobs())[0], stored_jobs)
        assert task_id in refused and "may still be running" in refused
        persistence._save_task_extra({"endTs": int(time.time() * 1000)}, task_id)
        assert tick(4.0) == 1
        assert daemon.runs == 2
        assert load_jobs()[0]["running_task_id"] == second
        # The ended task's kept directory is gone; the new run's stays while its task runs,
        # and goes once that task ends even though its job was removed meanwhile.
        now_kept = [p for p in (tmp_path / "cron" / "runs").iterdir() if p.is_dir()]
        assert len(now_kept) == 1 and now_kept[0] != kept[0]
        assert cron_agent.apply_job_action("remove", job["id"]) == ""
        persistence._save_task_extra({"endTs": int(time.time() * 1000)}, second)
        # A run's own file of the claim's suffix, naming an ended task, is no claim.
        working = tmp_path / "cron" / "runs" / "other-job-a1b2c3"
        working.mkdir()
        (working / f"notes{cron_agent._CLAIM_SUFFIX}").write_text(task_id)
        assert tick(5.0) == 0
        assert list((tmp_path / "cron" / "runs").iterdir()) == [working]
    finally:
        daemon.close()


def test_an_edit_during_an_unresolved_run_keeps_the_claim_of_its_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job edited while its run's task may still be running stays claimed by that task.

    The run's outcome is the old task's and is not recorded on the
    edited job (test_apply_job_action_pause_resume_update_remove), but
    the daemon task the run left behind still works in the job's chat
    directory: the edited job keeps that task's claim, so neither a due
    tick nor "run now" launches it before the task's row is finished.
    The run is held at its dispatch while the edit lands, then the
    daemon stand-in names the run's task and drops the run.
    """
    from kiss.agents.sorcar import persistence

    first, _ = persistence._add_task("say good morning", "")
    second, _ = persistence._add_task("say good evening", "")
    daemon = _NamesThenDropsDaemon([first, second])
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    try:
        job = _create(cron_job(
            "create", name="morning", prompt="say good morning", schedule="every 1m",
            in_chat=True,
        ))
        with Pause(cron_agent._run_prompt_job.__code__, any_call) as held:
            assert cron_agent.apply_job_action("run_now", job["id"]) == ""
            assert held.paused.wait(30), "the run never reached its dispatch"
            assert cron_agent.apply_job_action(
                "update", job["id"], name="evening", schedule="every 1m",
                what="say good evening",
            ) == ""
            held.release()
        stored = _wait_for_run(job["id"])
        assert stored["prompt"] == "say good evening" and stored["last_status"] == ""
        assert stored["running_task_id"] == first
        _set_job_fields(job["id"], next_run_at=1.0)
        assert tick(2.0) == 0
        refused = cron_agent.start_job((stored_jobs := load_jobs())[0], stored_jobs)
        assert first in refused and "may still be running" in refused
        assert daemon.runs == 1
        persistence._save_task_extra({"endTs": int(time.time() * 1000)}, first)
        assert tick(3.0) == 1
        assert daemon.runs == 2
        assert load_jobs()[0]["running_task_id"] == second
    finally:
        daemon.close()


#: ``kiss-cron``'s entry point, with the 20-s wait for a stop's confirmation (to
#: ``$STOP_GRACE`` seconds) and the 40-s wait for the stopped runs cut short.  Once the
#: client has folded an event naming its task, the file ``$NAMED_MARKER`` exists.
_CLI_WITH_SHORT_STOP_GRACE = (
    "import os, signal\n"
    "from kiss.agents.sorcar import cron_agent, daemon_client\n"
    "absorb = daemon_client._Observed.absorb\n"
    "def traced_absorb(self, event, charged):\n"
    "    absorb(self, event, charged)\n"
    "    if self.task_id:\n"
    "        open(os.environ['NAMED_MARKER'], 'a').close()\n"
    "daemon_client._Observed.absorb = traced_absorb\n"
    # A pytest worker launched as an asynchronous shell job inherits SIG_IGN.
    # Establish the interactive CLI precondition this test exercises explicitly.
    "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
    "daemon_client._STOP_CONFIRM_GRACE_SECONDS = float(os.environ['STOP_GRACE'])\n"
    "cron_agent._STOP_RUNS_GRACE_SECONDS = 10.0\n"
    "cron_agent.main()\n"
)


@posix_only("the CLI is interrupted with SIGINT")
@pytest.mark.parametrize(
    ("confirms", "store_locked"), [(True, False), (False, False), (False, True)],
    ids=["stop-confirmed", "stop-ignored", "store-locked"],
)
@pytest.mark.parametrize(
    "mode", [["--tick"], ["--daemon", "--interval", "1"]], ids=["tick", "daemon"],
)
def test_interrupted_cli_scheduler_stops_the_task_of_its_running_prompt_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: list[str], confirms: bool,
    store_locked: bool,
) -> None:
    """Ctrl-C on ``kiss-cron --tick`` / ``--daemon`` stops a fresh-session prompt job's task.

    The interrupted run only set the job's cancel event: the thread that
    turns it into the daemon's ``stop`` died with the exiting process,
    so the task ran on while its scratch directory was removed (review
    R2 of audit 2026-11-10, S3 F3).  The run now waits, bounded, for the
    stop: a confirmed one frees the scratch directory, an ignored one
    keeps it and leaves the task's row on the job as its claim.  The
    daemon is the module's local-WSS stand-in, the CLI ``kiss-cron``'s
    entry point.

    ``store-locked`` (review r2 R1): this process holds the store lock
    until the CLI has exited, so the run's thread is abandoned waiting
    for it and the store never gets the outcome.  The claim holds all
    the same, from the kept run directory; ``stop-ignored`` makes that
    directory read-only, so there the store's claim holds alone.
    """
    from kiss.agents.sorcar import persistence

    task_id, _ = persistence._add_task("think hard", "")
    daemon = _StopKillDaemon() if confirms else _IgnoresStopDaemon([task_id])
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    job = _create(cron_job(
        "create", name="slow", prompt="think hard", schedule="every 1h", deliver="none",
    ))
    _set_job_fields(job["id"], next_run_at=time.time())
    # A confirmed stop ends the wait at once: its grace only bounds a slow round trip.
    grace = "10" if confirms else "0.5"
    named = tmp_path / "named"
    with Pause(type(daemon)._handle.__code__, any_call) as run_arrived:
        cli = subprocess.Popen(
            [sys.executable, "-c", _CLI_WITH_SHORT_STOP_GRACE, *mode],
            env=source_pinned_env(
                HOME=str(tmp_path), USERPROFILE=str(tmp_path), STOP_GRACE=grace,
                NAMED_MARKER=str(named),
            ),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            assert run_arrived.paused.wait(60), "the prompt job never reached the daemon"
            run_arrived.release()
            if not confirms:  # the CLI has read the task's id before it is interrupted
                deadline = time.monotonic() + 30
                while not named.exists():
                    assert cli.poll() is None, "the CLI exited before it read its task's id"
                    assert time.monotonic() < deadline, "the CLI never read its task's id"
                    time.sleep(0.05)
            if not (confirms or store_locked):
                next((tmp_path / "cron" / "runs").iterdir()).chmod(0o500)
            with cron_agent._jobs_lock(blocking=True) if store_locked else contextlib.nullcontext():
                cli.send_signal(signal.SIGINT)
                assert cli.wait(timeout=60) == -signal.SIGINT
            assert daemon.wait_for_command("stop"), "the CLI exited before it stopped its task"
        finally:
            cli.kill()
            cli.wait(timeout=10)
            daemon.close()
    stored = load_jobs()[0]
    kept = list((tmp_path / "cron" / "runs").iterdir())
    if confirms:
        assert kept == [] and not stored.get("running_task_id")
        return
    assert len(kept) == 1
    if store_locked:
        assert not stored.get("last_summary"), "the run's outcome got past the held store lock"
    else:
        assert f"scratch directory {kept[0]} is kept" in stored["last_summary"]
        assert stored["running_task_id"] == task_id
    # Either way a due tick starts nothing while the task's row is unfinished, and runs
    # the job (an error: its daemon is gone) once the row has ended.
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 0, "the job was started again while its task may still be running"
    persistence._save_task_extra({"endTs": int(time.time() * 1000)}, task_id)
    assert tick(2.0) == 1


def test_cli_create_with_work_dir_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    """kiss-cron --create passes --work-dir and -m through, and --timeout for a command."""
    project = tmp_path / "project"
    project.mkdir()
    out = _run_cli(
        monkeypatch, capsys, "--create", "nightly", "--schedule", "0 12 * * *",
        "--prompt", "run the tests", "--work-dir", str(project), "-m", "some-model",
    )
    created = yaml.safe_load(out)["created"]
    assert created["work_dir"] == str(project.resolve())
    assert created["model_name"] == "some-model" and "timeout" not in created
    listed = yaml.safe_load(_run_cli(monkeypatch, capsys, "--list"))["jobs"][0]
    assert listed["work_dir"] == str(project.resolve())
    # A time limit is a command job's; a prompt job has none, and no job has a budget flag.
    out = _run_cli(
        monkeypatch, capsys, "--create", "limited", "--schedule", "0 13 * * *",
        "--prompt", "run the tests", "--timeout", "7200",
    )
    assert "a prompt job has no time limit" in yaml.safe_load(out)["error"]
    out = _run_cli(
        monkeypatch, capsys, "--create", "sweep", "--schedule", "0 14 * * *",
        "--command", "true", "--timeout", "7200",
    )
    assert yaml.safe_load(out)["created"]["timeout"] == 7200.0
    with pytest.raises(SystemExit):
        _run_cli(
            monkeypatch, capsys, "--create", "capped", "--schedule", "0 15 * * *",
            "--prompt", "p", "--budget", "2",
        )
    assert len(load_jobs()) == 2


def _ensure(prompt: str = "do the thing") -> dict:
    """Parse the reply of ``cron_job("ensure")`` for the test's weekly job spec."""
    return dict(yaml.safe_load(
        cron_job("ensure", name="weekly thing", schedule="0 1 * * 6", prompt=prompt)
    ))


def test_ensure_creates_once_keeps_an_enabled_job_and_resumes_a_paused_one() -> None:
    """``ensure`` is keyed by name: created, then ``exists``, then ``resumed`` after a pause.

    A same-named job with another prompt is still one job (the name is
    the identity), while ``create`` of the identical spec is refused as a
    duplicate; the store's lock makes racing ``ensure`` calls create one.
    """
    assert yaml.safe_load(cron_job("ensure", command="x")) == {
        "error": "ensure requires name and schedule",
    }
    created = _ensure()
    assert "created" in created, created
    job_id = created["created"]["id"]
    assert _ensure() == {"exists": created["created"]}
    assert _ensure("do it differently")["exists"]["id"] == job_id
    refused = cron_job("create", name="weekly thing", schedule="0 1 * * 6", prompt="do the thing")
    assert "duplicate" in yaml.safe_load(refused)["error"]
    cron_job("pause", job_id=job_id)
    assert load_jobs()[0]["enabled"] is False
    assert _ensure()["resumed"]["id"] == job_id
    assert load_jobs()[0]["enabled"] is True
    assert len(load_jobs()) == 1
    # A hand-renamed equivalent job (same prompt, schedule, delivery) is the job too.
    _set_job_fields(job_id, name="my renamed weekly thing")
    assert _ensure()["exists"]["id"] == job_id
    cron_job("pause", job_id=job_id)
    assert _ensure()["resumed"]["id"] == job_id
    assert len(load_jobs()) == 1

    barrier = threading.Barrier(6, timeout=30)
    replies: list[dict[str, Any]] = []
    threads = [
        threading.Thread(target=_ensure_raced, args=(barrier, i, replies), daemon=True)
        for i in range(6)
    ]
    try:
        for thread in threads:
            thread.start()
    finally:
        if not all(thread.ident for thread in threads):
            barrier.abort()  # the started ones leave the barrier
        for thread in threads:
            if thread.ident:
                thread.join(60)
    assert not any(thread.is_alive() for thread in threads)
    raced = [job for job in load_jobs() if job["name"] == "raced"]
    assert len(raced) == 1, raced
    assert len(replies) == 6, replies
    assert sorted(next(iter(reply)) for reply in replies) == ["created", *["exists"] * 5]
    assert {next(iter(reply.values()))["id"] for reply in replies} == {raced[0]["id"]}


def _ensure_raced(barrier: threading.Barrier, i: int, replies: list[dict[str, Any]]) -> None:
    """Ensure the job "raced" with prompt ``p<i>`` once all *barrier*'s parties are here."""
    barrier.wait()
    replies.append(yaml.safe_load(
        cron_job("ensure", name="raced", schedule="every 1h", prompt=f"p{i}")
    ))


def test_ensure_of_a_finished_one_shot_reports_the_resume_error() -> None:
    """A paused one-shot job that already ran cannot be re-enabled by ``ensure`` either."""
    created = _create(cron_job("create", name="once", schedule="5m", prompt="ping"))
    _set_job_fields(created["id"], enabled=False, next_run_at=None)
    reply = yaml.safe_load(cron_job("ensure", name="once", schedule="5m", prompt="ping"))
    assert reply == {
        "error": f"one-shot job {created['id']!r} already ran; create a new job instead",
    }


def _wait_for_run(job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    """Wait until the job's run thread finished and return the stored job."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if job_id not in cron_agent.running_job_ids():
            return next(job for job in load_jobs() if job["id"] == job_id)
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} still running after {timeout}s")


def test_apply_job_action_pause_resume_update_remove(tmp_path: Path) -> None:
    """The Schedule subpanel's buttons edit the stored job in place."""
    job = _create(cron_job(
        "create", name="hello", command="echo hi", schedule="every 5m",
    ))
    job_id = job["id"]
    assert cron_agent.apply_job_action("pause", job_id) == ""
    assert load_jobs()[0]["enabled"] is False
    assert cron_agent.apply_job_action("resume", job_id) == ""
    assert load_jobs()[0]["enabled"] is True

    # An update keeps the job's kind (a command job stays one) and
    # recomputes the next run only when the schedule changed.
    before = load_jobs()[0]["next_run_at"]
    assert cron_agent.apply_job_action(
        "update", job_id, name=" greeter ", schedule="every 5m", what="echo bye",
    ) == ""
    updated = load_jobs()[0]
    assert updated["name"] == "greeter"
    assert updated["command"] == "echo bye" and not updated.get("prompt")
    assert updated["next_run_at"] == before
    assert cron_agent.apply_job_action(
        "update", job_id, name="greeter", schedule="2h", what="echo bye",
    ) == ""
    updated = load_jobs()[0]
    assert updated["schedule"] == "2h" and updated["one_shot"] is True
    assert updated["next_run_at"] > before

    # An update while the job runs: the run's outcome is the old task's,
    # so it does not retire, back off or stamp the edited job (audit
    # 2026-11-07, A07-2); the run's output is in the job's log all the same.
    go = tmp_path / "go"
    assert cron_agent.apply_job_action(
        "update", job_id, name="greeter", schedule="every 5m", what=_gated(go, "echo old"),
    ) == ""
    _set_job_fields(job_id, until_delivered=True)
    covered = load_jobs()[0]["covered_until"]
    try:
        assert cron_agent.apply_job_action("run_now", job_id) == ""
        assert cron_agent.apply_job_action(
            "update", job_id, name="greeter", schedule="every 2h", what="echo new",
        ) == ""
    finally:
        # A failed assertion too waits for the released run before KISS_HOME is restored.
        go.touch()
        edited = _wait_for_run(job_id)
    assert edited["command"] == "echo new" and edited["schedule"] == "every 2h"
    assert edited["enabled"] is True and edited["next_run_at"] is not None
    assert edited["last_status"] != "ok" and edited["covered_until"] == covered
    log = (tmp_path / "cron" / "output" / f"{job_id}.md").read_text(encoding="utf-8")
    assert "old" in log

    assert cron_agent.apply_job_action("remove", job_id) == ""
    assert load_jobs() == []


def _gated(gate: Path, then: str) -> str:
    """Return an sh command that waits (up to a minute) for the file *gate*, then runs *then*."""
    return (
        f"for _ in $(seq 1200); do [ -e {shlex.quote(gate.as_posix())} ] && break; "
        f"sleep 0.05; done; {then}"
    )


def test_apply_job_action_errors() -> None:
    job = _create(cron_job("create", name="p", prompt="summarize", schedule="every 1h"))
    job_id = job["id"]
    assert cron_agent.apply_job_action("pause", "nope") == "no job with id 'nope'"
    assert cron_agent.apply_job_action("explode", job_id) == "unknown action 'explode'"
    assert cron_agent.apply_job_action(
        "update", job_id, name="", schedule="every 1h", what="x",
    ) == "the name, the schedule and the task must not be empty"
    assert cron_agent.apply_job_action(
        "update", job_id, name="p", schedule="whenever", what="x",
    ).startswith("Unsupported schedule 'whenever':")
    assert cron_agent.apply_job_action(
        "update", job_id, name="p", schedule="2000-01-01T00:00:00", what="x",
    ) == "schedule '2000-01-01T00:00:00' never fires (in the past?)"
    stored = load_jobs()[0]
    assert stored["schedule"] == "every 1h" and stored["prompt"] == "summarize"
    # A finished one-shot cannot be resumed.
    _set_job_fields(job_id, enabled=False, one_shot=True, next_run_at=None)
    assert "already ran" in cron_agent.apply_job_action("resume", job_id)
    # A prompt job's update replaces its prompt.
    _set_job_fields(job_id, enabled=True, one_shot=False, next_run_at=1.0)
    assert cron_agent.apply_job_action(
        "update", job_id, name="p", schedule="every 1h", what="digest",
    ) == ""
    assert load_jobs()[0]["prompt"] == "digest"


def test_apply_job_action_create_schedules_a_job() -> None:
    """The Schedule header's + form: a prompt or command job with the tool's defaults."""
    create = cron_agent.apply_job_action
    assert create("create", "", "Digest", "every 1d", "summarize email") == ""
    (job,) = load_jobs()
    assert (job["name"], job["schedule"], job["prompt"], job["command"]) == (
        "Digest", "every 1d", "summarize email", "",
    )
    assert job["deliver"] == "local" and job["enabled"] is True
    assert job["next_run_at"] > time.time()
    assert create(
        "create", "ignored", " Backup ", " 0 3 * * * ", "rsync -a src dst", kind="command",
    ) == ""
    backup = load_jobs()[1]
    assert (backup["name"], backup["schedule"], backup["prompt"], backup["command"]) == (
        "Backup", "0 3 * * *", "", "rsync -a src dst",
    )
    # Refusals: a blank field, an unknown kind, a bad schedule and a
    # duplicate leave the two jobs alone.
    blank = "the name, the schedule and the task must not be empty"
    assert create("create", "", "", "every 1d", "x") == blank
    assert create("create", "", "N", "  ", "x") == blank
    assert create("create", "", "N", "every 1d", " ") == blank
    assert create("create", "", "N", "every 1d", "x", kind="both") == "unknown job kind 'both'"
    assert create("create", "", "N", "whenever", "x").startswith("Unsupported schedule 'whenever':")
    assert create("create", "", "Digest", "every 1d", "summarize email").startswith(
        "duplicate: job "
    )
    assert len(load_jobs()) == 2


def test_apply_job_action_run_now_starts_a_thread_once(tmp_path: Path) -> None:
    """``run_now`` returns at once; the job runs in its own thread; a second start is refused.

    Until the run is over, that is: its end frees the job for the next
    start (a run in another process is covered in
    ``test_cron_concurrent_runs``).
    """
    go = tmp_path / "go"
    job = _create(cron_job(
        "create", name="slow", command=_gated(go, "echo ran now"), schedule="every 1d",
    ))
    job_id = job["id"]
    cron_job("pause", job_id=job_id)
    try:
        assert cron_agent.apply_job_action("run_now", job_id) == ""
        assert job_id in cron_agent.running_job_ids()
        assert cron_agent.apply_job_action("run_now", job_id) == (
            f"job {job_id!r} is already running"
        )
    finally:
        # A failed assertion too waits for the released run before KISS_HOME is restored.
        go.touch()
        stored = _wait_for_run(job_id)
    assert stored["last_status"] == "ok"
    assert stored["last_summary"] == "ran now"
    assert stored["enabled"] is False, "a run now does not resume a paused job"
    assert cron_agent.apply_job_action("run_now", "nope") == "no job with id 'nope'"
    assert cron_agent.apply_job_action("run_now", job_id) == ""
    assert _wait_for_run(job_id)["last_summary"] == "ran now"


def _stops_a_run(local_vars: dict[str, Any]) -> bool:
    """Whether an injection is a scheduler's stop ending one of its runs (for ``Pause``)."""
    return local_vars["exc_type"] is cron_agent._HostStopping


@posix_only("the jobs are sh commands")
def test_a_scheduler_stopped_outside_an_event_loop_refuses_a_run_only_while_it_stops(
    tmp_path: Path,
) -> None:
    """A host with no event loop starts nothing while its scheduler's stop is at work.

    The stop ends the runs that are alive when it looks, once: a ``run_now``
    handled after that look started a run that nobody stopped (audit
    2026-11-21).  Such a host goes on once the stop has returned, as the
    harness daemons that stop a scheduler in their teardown do: a run asked
    for then is started.  A daemon's stop is covered in ``tests/server``.
    """
    up = tmp_path / "up"
    running = _create(cron_job(
        "create", name="running", schedule="every 1d",
        # ends by itself if left behind
        command=f"touch {shlex.quote(up.as_posix())}; sleep 60",
    ))
    late = _create(cron_job("create", name="late", command="echo late", schedule="every 1d"))
    stop_event = start_scheduler_thread(interval=3600)
    stopper = threading.Thread(
        target=cron_agent.stop_scheduler_thread, args=(stop_event,), daemon=True,
    )
    try:
        assert cron_agent.apply_job_action("run_now", running["id"]) == ""
        assert wait_for(up.exists), "the job never started"
        with Pause(tool_interrupt.inject_async_exception.__code__, _stops_a_run) as stop:
            stopper.start()
            assert stop.paused.wait(30)
            asked_meanwhile = cron_agent.apply_job_action("run_now", late["id"])
    finally:
        _end_stop(stopper, stop_event)
    assert asked_meanwhile == (
        f"job {late['id']!r} is not started: the scheduler's host is shutting down"
    )
    assert cron_agent.apply_job_action("run_now", late["id"]) == ""
    assert _wait_for_run(late["id"])["last_summary"] == "late"


def _end_stop(stopper: threading.Thread, stop_event: cron_agent.SchedulerStop) -> None:
    """Wait for *stopper*, the stop of *stop_event*'s scheduler; stop it here if never started."""
    if stopper.ident is None:
        _stop_scheduler(stop_event)
    else:
        stopper.join(60)
        assert not stopper.is_alive() and not stop_event.thread.is_alive()


def _bystander(done: threading.Event, interrupted: list[BaseException]) -> None:
    """Wait for *done* in short slices, noting what is raised in this thread meanwhile."""
    try:
        while not done.wait(0.01):
            pass
    except BaseException as e:  # noqa: BLE001 - a Stop meant for another thread
        interrupted.append(e)


@posix_only("the job is an sh command")
def test_a_stop_is_raised_in_the_run_it_found_and_in_no_thread_started_since(
    tmp_path: Path,
) -> None:
    """A scheduler's stop raises its Stop in a run that executes its job, and nowhere else.

    The Stop is raised by thread id.  A run that ended after the stop had
    found it alive left its id to the next thread started, which was then
    stopped in its place.  The stop is held here just before it raises the
    Stop, and the run ends its job meanwhile: its thread stays until the
    stop has passed, so no thread started since has its id.
    """
    up, go = tmp_path / "up", tmp_path / "go"
    job = _create(cron_job(
        "create", name="ending", schedule="every 1d",
        command=f"touch {shlex.quote(up.as_posix())}; {_gated(go, 'echo over')}",
    ))
    stop_event = start_scheduler_thread(interval=3600)
    stopper = threading.Thread(
        target=cron_agent.stop_scheduler_thread, args=(stop_event,), daemon=True,
    )
    done = threading.Event()
    interrupted: list[BaseException] = []
    bystanders = [
        threading.Thread(target=_bystander, args=(done, interrupted), daemon=True)
        for _ in range(8)
    ]
    try:
        assert cron_agent.apply_job_action("run_now", job["id"]) == ""
        run = cron_agent._running[job["id"]]
        assert wait_for(up.exists), "the job never started"
        with Pause(tool_interrupt.inject_async_exception.__code__, _stops_a_run) as stop:
            stopper.start()
            assert stop.paused.wait(30)
            go.touch()
            assert wait_for(lambda: load_jobs()[0]["last_summary"] == "over")
            run.join(0.5)  # ended, unless it waits for the stop that found it
            for bystander in bystanders:
                bystander.start()
    finally:
        go.touch()
        try:
            _end_stop(stopper, stop_event)
        finally:  # the bystanders end even when the stop fails
            done.set()
            for bystander in bystanders:
                if bystander.ident is not None:
                    bystander.join(10)
    assert not any(bystander.is_alive() for bystander in bystanders)
    assert interrupted == []
    assert not run.is_alive() and load_jobs()[0]["last_summary"] == "over"


def _joins_a_run(local_vars: dict[str, Any]) -> bool:
    """Whether a ``Thread.join`` waits for a run thread to end, as a stop does (for ``Pause``)."""
    return isinstance(local_vars["self"], cron_agent._RunThread)


def test_a_stop_that_finds_a_run_thread_before_its_run_leaves_the_stop_to_the_thread(
    capfd: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture,
) -> None:
    """A run thread stopped before it executes its job ends by itself, the job not run.

    A Stop raised in the thread there, outside everything that handles
    a Stop, escaped it as a traceback in the host's log.
    """
    job = _create(cron_job("create", name="early", command="echo ran", schedule="every 1d"))
    stop_event = start_scheduler_thread(interval=3600)
    stopper = threading.Thread(
        target=cron_agent.stop_scheduler_thread, args=(stop_event,), daemon=True,
    )
    entering = Pause(cron_agent._run_locked.__code__, any_call)
    waiting = Pause(threading.Thread.join.__code__, _joins_a_run)
    with caplog.at_level("INFO", logger=cron_agent.__name__):
        try:
            with Pauses(entering, waiting):
                assert cron_agent.apply_job_action("run_now", job["id"]) == ""
                assert entering.paused.wait(30)
                stopper.start()
                assert waiting.paused.wait(30)  # the stop has looked, and found the thread
                entering.release()
        finally:
            _end_stop(stopper, stop_event)
    assert f"Cron job {job['id']} stopped: its host is exiting" in caplog.text
    assert "Traceback" not in capfd.readouterr().err
    assert load_jobs()[0]["last_status"] == ""


def test_a_scheduler_pass_that_outlives_its_schedulers_stop_starts_nothing() -> None:
    """A pass still selecting when its scheduler is stopped claims and starts nothing.

    The stop waits a bounded time for the pass it finds at work; a pass a
    stalled read holds for longer went on to claim the due job and start
    its run after the stop had returned, a run nobody stops.  The job
    stays due for the next scheduler.
    """
    job = _create(cron_job("create", name="due", command="echo ran", schedule="1h"))
    _set_job_fields(job["id"], next_run_at=time.time() - 1)
    stop = threading.Event()
    scheduler = threading.Thread(target=cron_agent.run_scheduler, args=(stop, 3600), daemon=True)
    try:
        with Pause(cron_agent.running_job_ids.__code__, any_call) as selecting:
            scheduler.start()
            try:
                assert selecting.paused.wait(30)
            finally:
                stop.set()
    finally:  # a failed pause too waits for the stopped scheduler
        if scheduler.ident is not None:
            scheduler.join(30)
    assert not scheduler.is_alive() and cron_agent.running_job_ids() == set()
    stored = load_jobs()[0]
    assert (stored["enabled"], stored["last_status"]) == (True, "")
    assert tick() == 1
    assert load_jobs()[0]["last_summary"] == "ran"


def test_a_scheduler_started_on_the_event_loop_of_a_stopped_one_starts_runs_again() -> None:
    """A new scheduler host ends the refusal a stopped one left on its event loop.

    A stopped host's loop can still bring requests for a run, which are
    refused until that loop is closed.  A scheduler started on it meanwhile
    (an in-process restart) is a host that stops what it starts: were it
    refused too, it would run nothing.
    """
    job = _create(cron_job("create", name="again", command="echo again", schedule="every 1d"))
    job_id = job["id"]

    async def _restart() -> list[str]:
        await asyncio.to_thread(cron_agent.stop_scheduler_thread, start_scheduler_thread(3600))
        asked = [cron_agent.apply_job_action("run_now", job_id)]
        restarted = start_scheduler_thread(3600)
        try:
            asked.append(cron_agent.apply_job_action("run_now", job_id))
            await asyncio.to_thread(_wait_for_run, job_id)
        finally:
            await asyncio.to_thread(cron_agent.stop_scheduler_thread, restarted)
        return asked

    refused = f"job {job_id!r} is not started: the scheduler's host is shutting down"
    assert asyncio.run(_restart()) == [refused, ""]
    assert load_jobs()[0]["last_summary"] == "again"


@pytest.mark.usefixtures("pacific_machine")
def test_run_context_names_time_window_and_previous_result() -> None:
    """The block carries now, the schedule, the window start, the previous attempt, its result."""
    job = {
        "id": "abcd1234", "schedule": "every 1h", "previous_run_at": _ts(2026, 3, 2, 9, 0),
        "covered_until": _ts(2026, 3, 2, 8, 0), "last_status": "failed",
        "last_summary": "x" * 2000 + "\nlast line",
    }
    block = cron_agent.run_context(job, now=_ts(2026, 3, 2, 10, 0))
    lines = block.splitlines()
    assert lines[0] == "# Run context"
    assert lines[1] == "- Now: 2026-03-02 10:00:00 PST (2026-03-02 18:00 UTC)"
    assert lines[2] == "- Schedule: every 1h"
    assert lines[3] == (
        "- Window start: 2026-03-02 08:00:00 PST (the last successful run; cover everything since)"
    )
    assert lines[4] == "- Previous attempt: 2026-03-02 09:00:00 PST (failed)"
    assert lines[5] == "- Previous result (failed, tail):"
    assert lines[-2] == "last line" and "x" * 1400 in lines[-3]
    assert lines[-1].endswith("/abcd1234.md itself: do not write a log.")
    first = cron_agent.run_context({"id": "x"}, now=_ts(2026, 3, 2, 10, 0))
    assert "- Window start: not set (no successful run yet; use your judgement)" in first
    assert "- Previous attempt: none (first run)" in first
    assert "Previous result" not in first
    interval_job = {
        "id": "y", "last_run_at": _ts(2026, 3, 2, 9, 0), "next_run_at": _ts(2026, 3, 2, 10, 0),
        "previous_run_at": _ts(2026, 3, 2, 8, 0), "last_status": "failed",
    }
    second = cron_agent.run_context(interval_job, now=_ts(2026, 3, 2, 10, 0))
    assert "- Window start: 2026-03-02 09:00:00 PST (one schedule interval back)" in second
    # A new job's watermark is its creation until a run succeeds.
    fresh = {"id": "z", "created_at": _ts(2026, 3, 2, 7, 0), "covered_until": _ts(2026, 3, 2, 7, 0)}
    assert (
        "- Window start: 2026-03-02 07:00:00 PST (the job was created; no run has "
        "succeeded yet; cover everything since)"
    ) in cron_agent.run_context(fresh, now=_ts(2026, 3, 2, 10, 0))


def test_covered_until_advances_on_success_or_silence_and_survives_failures(
    tmp_path: Path,
) -> None:
    """The watermark starts at creation, moves to the start of an ok/silent run, never on error."""
    job = _create(cron_job("create", name="cov", command="echo fine", schedule="every 1d"))
    stored = next(j for j in load_jobs() if j["id"] == job["id"])
    assert stored["covered_until"] == stored["created_at"]
    before = time.time()
    cron_agent.apply_job_action("run_now", job["id"])  # a run now never sets last_run_at
    stored = _wait_for_run(job["id"])
    assert stored["last_status"] == "ok" and stored["last_run_at"] is None
    assert before <= stored["covered_until"] <= time.time()
    covered = stored["covered_until"]
    _set_job_fields(job["id"], command="exit 3")
    cron_agent.apply_job_action("run_now", job["id"])
    failed = _wait_for_run(job["id"])
    assert failed["last_status"] == "error" and failed["covered_until"] == covered
    _set_job_fields(job["id"], command="true", last_status="")  # empty output: silent
    cron_agent.apply_job_action("run_now", job["id"])
    silent = _wait_for_run(job["id"])
    assert silent["last_status"] == "silent" and silent["covered_until"] > covered


def test_repeated_identical_failure_is_delivered_once_and_keeps_its_schedule(
    tmp_path: Path,
) -> None:
    """The second identical failure is not written to the log; the next run is not postponed."""
    job = _create(cron_job(
        "create", name="broken", command="echo same-error >&2; exit 3",
        schedule="every 1m",
    ))
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    first = load_jobs()[0]
    assert first["last_status"] == "error" and first["failure_streak"] == 0
    log_path = tmp_path / "cron" / "output" / f"{job['id']}.md"
    assert log_path.read_text(encoding="utf-8").count("same-error") == 1
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    second = load_jobs()[0]
    assert second["failure_streak"] == 1
    assert second["last_delivery"] == ["repeat of the previous failure (1): not delivered again"]
    assert second["next_run_at"] == compute_next_run("every 1m", 2.0)  # no back-off
    assert log_path.read_text(encoding="utf-8").count("same-error") == 1
    # A different failure (or a success) resets the streak and is delivered.
    _set_job_fields(job["id"], next_run_at=1.0, command="echo other-error >&2; exit 4")
    assert tick(2.0) == 1
    third = load_jobs()[0]
    assert third["failure_streak"] == 0
    assert log_path.read_text(encoding="utf-8").count("other-error") == 1
    # A failure whose delivery failed is not one the user has: its repeat is
    # delivered again, not suppressed (audit 2026-11-07, A07-5).
    _set_job_fields(job["id"], next_run_at=1.0, deliver="nowhere:1",
                    command="echo third-error >&2; exit 5")
    assert tick(2.0) == 1
    assert load_jobs()[0]["last_delivery"] == ["error: unknown channel 'nowhere'"]
    assert log_path.read_text(encoding="utf-8").count("third-error") == 1
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    again = load_jobs()[0]
    assert again["last_delivery"] == ["error: unknown channel 'nowhere'"]
    assert again["failure_streak"] == 0
    assert log_path.read_text(encoding="utf-8").count("third-error") == 2
    # A failure whose one line is longer than the summary the store keeps
    # of it repeats like any other.
    _set_job_fields(job["id"], next_run_at=1.0, deliver="local",
                    command="printf 'long-error %05000d\\n' 0 >&2; exit 6")
    assert tick(2.0) == 1
    assert len(load_jobs()[0]["last_summary"]) == cron_agent.MAX_STORED_SUMMARY_CHARS
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    assert load_jobs()[0]["failure_streak"] == 1
    assert log_path.read_text(encoding="utf-8").count("long-error") == 1


def test_prompt_job_naming_an_unconnected_connector_does_not_dispatch(
    prompt_daemon: _AnsweringDaemon,
) -> None:
    """A prompt that names Gmail with no Gmail connection fails before any daemon call.

    A daemon stand-in is reachable, so a run that was dispatched all the
    same would reach it and be kept in its ``runs``.
    """
    job = _create(cron_job(
        "create", name="mail", prompt="Summarise my Gmail inbox", schedule="every 1h",
        deliver="none",
    ))
    _set_job_fields(job["id"], next_run_at=1.0)
    assert tick(2.0) == 1
    stored = load_jobs()[0]
    assert stored["last_status"] == "error"
    assert prompt_daemon.runs == []
    assert stored["last_summary"].startswith("Gmail is not connected: this scheduled job")
    assert "/gmail authenticate" in stored["last_summary"]
    # The job stays on its schedule, and the message says so (no back-off).
    assert "tries again at each scheduled time" in stored["last_summary"]
    assert stored["next_run_at"] == compute_next_run("every 1h", 2.0)
    assert cron_agent.connector_problem("list my open pull requests") is None
    # A connector's word inside another word names no connector: such a job
    # was held back for a calendar and a drive it never mentioned (audit
    # 2026-11-21, S3 F4).  A word it starts ("gmails") still names it.
    assert cron_agent.connector_problem("run orgcalc.py, then bigdrive-sync") is None
    assert cron_agent.connector_problem("count my gmails") is not None


def test_every_connector_word_resolves_to_a_sea_with_a_status_hook() -> None:
    """Each SEA named by CONNECTOR_WORDS exposes connection_status(); none is connected here."""
    import importlib

    from kiss.agents.third_party_agents._google_oauth import GoogleSession

    for word, (sea, label) in cron_agent.CONNECTOR_WORDS.items():
        module = importlib.import_module(f"kiss.agents.third_party_agents.{sea}.{sea}_sea")
        assert module.connection_status() == "", (word, sea)
        problem = cron_agent.connector_problem(f"check {word} now")
        assert problem is not None and problem.startswith(f"{label} is not connected"), word
        # The sidebar section that reconnects it, by the title it has there.
        assert f"Open the Connectors panel (or /{sea} authenticate)" in problem, word
        # A job that mentions reconnecting is held once its run failed on the
        # connector, whether the failure names its label, its command or, as
        # the error of a signed-out Google tool does, its service id.
        with pytest.raises(RuntimeError, match="is not connected") as signed_out:
            GoogleSession(module._SERVICE).get("https://www.googleapis.com")
        for failure in (label, f"/{sea} authenticate failed", str(signed_out.value)):
            held = cron_agent.connector_problem(f"reconnect {word}", failure=failure)
            assert held == problem, (word, failure)
    assert cron_agent.CONNECTOR_WORDS["googlechat"][0] == "googlechat"


def test_connector_preflight_skips_authentication_and_in_chat_jobs() -> None:
    """A job that reconnects a connector, or runs in a chat with a person, is never held back."""
    assert cron_agent.connector_problem("Summarise my Gmail inbox") is not None
    assert cron_agent.connector_problem("/gmail authenticate") is None
    assert cron_agent.connector_problem("Reconnect Google Drive for me") is None
    assert cron_agent.connector_problem("Summarise my Gmail inbox", in_chat=True) is None
    # A prompt that reconnects keeps its exemption after a failure that does not
    # name the connector, and loses it once its own run failed on the connector.
    reconnect = "Reconnect Google Drive for me"
    assert cron_agent.connector_problem(reconnect, failure="Error code: 402") is None
    held = cron_agent.connector_problem(reconnect, failure="The Google Drive sign-in failed")
    assert held is not None and held.startswith("Google Drive is not connected")
    assert cron_agent.connector_problem(
        "Summarise my Gmail inbox", in_chat=True, failure="Gmail is not authenticated",
    ) is None


def test_a_prompt_that_mentions_authenticating_is_held_once_its_run_failed_on_the_connector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job whose own run reported the signed-out connector starts no further run.

    The hourly Gmail triage of the 2026-12-19 audit ("if Gmail is not
    authenticated, stop instead of trying to authenticate") was exempt
    from the pre-flight for the word alone and started an agent every
    hour for weeks.  No daemon runs here: a dispatched run ends with
    "Cannot connect to the sorcar daemon", a held one with the
    connector's message.
    """
    monkeypatch.delenv("KISS_SORCAR_LOCAL", raising=False)
    job = _create(cron_job(
        "create", name="triage", schedule="every 1h",
        prompt="Triage Gmail; if it is not authenticated, stop instead of trying to authenticate",
    ))
    dispatched = "Cannot connect to the sorcar daemon"
    # The first run is dispatched (the prompt may be the one that reconnects),
    # and so is the next after a failure that does not name the connector.
    assert dispatched in _run_due(job["id"])["last_summary"]
    assert dispatched in _run_due(job["id"])["last_summary"]
    # ... or that has the connector's name inside another word.
    other = _run_due(job["id"], last_summary="DebugMail API timed out")
    assert dispatched in other["last_summary"]
    # The run's own report named Gmail: the job is held, for free, and says so once.
    report = "<h3>Gmail triage didn't run: Gmail is not authenticated</h3>"
    held = _run_due(job["id"], last_summary=report)
    assert held["last_summary"].startswith("Gmail is not connected: this scheduled job")
    assert "/gmail authenticate" in held["last_summary"] and held["enabled"] is True
    again = _run_due(job["id"])
    assert again["last_delivery"] == ["repeat of the previous failure (1): not delivered again"]
    log = (tmp_path / "cron" / "output" / f"{job['id']}.md").read_text(encoding="utf-8")
    assert log.count("Gmail is not connected") == 1
    # Signed in again (the record a sign-in leaves): the job runs by itself.
    record = tmp_path / "third_party_agents" / "gmail" / "oauth.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(
        {"refresh_token": "r", "access_token": "a", "expires_at": time.time() + 3600}
    ), encoding="utf-8")
    assert dispatched in _run_due(job["id"])["last_summary"]
    # A connector whose error names its service id, not its label, is held too.
    drive = "Back up to Google Drive; if it is signed out, do not try to reconnect it"
    error = "google_drive is not connected; call authenticate_google_drive() first"
    held = _run_due(job["id"], prompt=drive, last_summary=error)
    assert held["last_summary"].startswith("Google Drive is not connected: this scheduled job")


def test_cron_prompt_sea_adds_the_scheduled_run_rules_to_the_prompt_it_is_given() -> None:
    """A scheduled run keeps the system prompt of a chat task and gets the scheduled-run rules.

    The rules keep the run unattended and quiet (no question to the
    user, ``[SILENT]`` when there is nothing to report) and do not
    forbid changing scheduled jobs; the SEA pins no setting, so the
    classifier chooses the run's prompt as it does for a chat task.
    """
    from kiss.agents.sorcar.cron_prompt_sea import CRON_RUN_RULES, CronPromptSea
    from kiss.core.base import SYSTEM_PROMPT

    sea = CronPromptSea()
    full = SYSTEM_PROMPT + "\n\n# House rule\nbe brief"
    assert sea.system_prompt(full) == full + CRON_RUN_RULES
    assert sea.system_prompt("custom base") == "custom base" + CRON_RUN_RULES
    assert "never call ask_user_question" in CRON_RUN_RULES
    assert "reply with exactly [SILENT]" in CRON_RUN_RULES
    assert "scheduled jobs" not in CRON_RUN_RULES
    assert sea.settings({"auto_classify": True}) == {"auto_classify": True}
