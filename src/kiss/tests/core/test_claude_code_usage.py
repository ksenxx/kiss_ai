# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Claude plan usage report of ``cc/`` models.

A fake ``claude`` executable on PATH answers the ``get_usage`` control
request the way the real CLI does (one ``control_response`` line on
stdout, then it waits for its stdin to close); the tests drive the real
:func:`~kiss.core.models.claude_code_usage.claude_usage` and the
daemon's ``getClaudeCodeUsage`` handler against it.

Covered: the rows of a subscriber's usage screen, every shape of answer
the CLI's schema allows (absent windows, plans without a Sonnet row,
usage credits with and without a monthly limit on a personal plan and
on a seat), a login without plan limits, a CLI that refuses the request,
exits or stays silent (while a process it started keeps its output pipe
open), and a CLI that is missing or cannot start.

Run::

    uv run pytest src/kiss/tests/core/test_claude_code_usage.py -v
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import signal
import stat
import threading
from pathlib import Path
from typing import Any

import pytest

# Read through the module at call time; see test_claude_code_subscription.
from kiss.core import config as config_module
from kiss.core.models.claude_code_usage import claude_usage
from kiss.core.processes import pid_alive
from kiss.server.commands import _CommandsMixin
from kiss.tests.conftest import install_cli_script, posix_only
from kiss.tests.core.test_claude_code_subscription import _FakeServer
from kiss.tests.server.pause import Pause

pytestmark = posix_only("the fake claude is a POSIX script")

_PANEL_TOKEN = "sk-ant-oat01-panel"
_RESET_ISO = "2026-11-26T18:59:59.943648+00:00"
_RESET_EPOCH = 1795719599

# The fake ``claude``: with $cfg[refusal] it prints those chunks to stderr
# and exits 1 without reading its stdin (a CLI too old for an option).
# Otherwise it reads the request, records it with argv, its pid and the
# credentials it sees, prints the chunks of $cfg[progress] to stderr and
# $cfg[lines] (REQUEST_ID standing for the id it was sent) and waits for
# its stdin to close, as the real CLI does.  Each stderr chunk is flushed
# and followed by a pause, so that it is read on its own.
# With $cfg[holder] it first starts a process in a session of its own that
# inherits its output pipe, and records that pid too; with $cfg[babbles]
# it never stops printing.
_FAKE_CLAUDE = """#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys, time
cfg = json.loads(pathlib.Path({cfg_path!r}).read_text())
def write_chunks(chunks):
    for chunk in chunks:
        sys.stderr.write(chunk)
        sys.stderr.flush()
        time.sleep(0.1)
if "refusal" in cfg:
    write_chunks(cfg["refusal"])
    sys.exit(1)
request = json.loads(sys.stdin.readline())
holder = subprocess.Popen(["sleep", "60"], start_new_session=True) if cfg.get("holder") else None
pathlib.Path({record_path!r}).write_text(json.dumps({{
    "argv": sys.argv[1:], "pid": os.getpid(), "request": request, "holder": holder and holder.pid,
    "env": {{k: os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")}},
}}))
write_chunks(cfg.get("progress", []))
for line in cfg["lines"]:
    print(line.replace("REQUEST_ID", request["request_id"]), flush=True)
while cfg.get("babbles"):
    print("still starting", flush=True)
    time.sleep(0.01)
sys.stdin.read()
"""


def _response(**reply: Any) -> str:
    """The stdout line of a control response to the usage request."""
    response = {"request_id": "REQUEST_ID", **reply}
    return json.dumps({"type": "control_response", "response": response})


def _usage(plan: str | None, limits: dict[str, Any] | None, available: bool = True) -> str:
    """The stdout line of a successful ``get_usage`` answer."""
    return _response(subtype="success", response={
        "session": {"total_cost_usd": 0},
        "subscription_type": plan,
        "rate_limits_available": available,
        "rate_limits": limits,
        "behaviors": None,
    })


def _window(used: Any, resets_at: Any = _RESET_ISO, **more: Any) -> dict[str, Any]:
    """A rate-limit window of the CLI's answer."""
    return {"utilization": used, "resets_at": resets_at, **more}


def _row(title: str, percent: int, resets_at: int | None = _RESET_EPOCH) -> dict[str, Any]:
    """The report's row for a window."""
    return {"title": title, "percent": percent, "resetsAt": resets_at}


class _FakeClaude:
    """The fake CLI on PATH and what it answers."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        self.cfg_path = tmp_path / "fake-claude.json"
        self.record_path = tmp_path / "request.json"
        install_cli_script(
            bin_dir / "claude",
            _FAKE_CLAUDE.format(cfg_path=str(self.cfg_path), record_path=str(self.record_path)),
        )
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    def answers(self, *lines: str, **cfg: Any) -> None:
        """Set the stdout *lines* the fake prints once asked (or its ``refusal``)."""
        self.cfg_path.write_text(json.dumps({"lines": lines, **cfg}))

    def asked(self) -> dict[str, Any]:
        """What the fake recorded when it was asked (argv, pid, request, env)."""
        record: dict[str, Any] = json.loads(self.record_path.read_text())
        return record


def _started_by(family: list[threading.Thread], frame_locals: dict[str, Any]) -> bool:
    """Note in *family* the thread that one of *family* starts; a *matching* that holds none."""
    if threading.current_thread() in family:
        family.append(frame_locals["self"])
    return False


def _pipes() -> set[tuple[int, int]]:
    """The pipes this process has open: of each its descriptor and the number of the pipe."""
    pipes = set()
    for name in os.listdir("/dev/fd"):
        # The descriptor of the listing itself is closed by now: it has no status.
        with contextlib.suppress(OSError):
            status = os.fstat(int(name))
            if stat.S_ISFIFO(status.st_mode):
                pipes.add((int(name), status.st_ino))
    return pipes


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _FakeClaude:
    """A fake ``claude`` on PATH, an API key in the environment, the subscription switch on."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-test")
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", True)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CLAUDE_CODE_OAUTH_TOKEN", _PANEL_TOKEN)
    return _FakeClaude(tmp_path, monkeypatch)


def test_a_subscribers_report_has_the_usage_screens_rows(fake_claude: _FakeClaude) -> None:
    """The CLI is asked once, as a bare engine on the subscription login, and is gone afterwards."""
    fake_claude.answers(
        "Warning: something on stderr",
        "42",
        json.dumps({"type": "system", "subtype": "init"}),
        json.dumps({"type": "control_response", "response": "not an object"}),
        _response(subtype="success", request_id="someone-else", response={}),
        _usage("max", {
            "five_hour": _window(23.7),
            "seven_day": _window(41, "2026-12-01T09:00:00Z"),
            "seven_day_opus": _window(77),
            "seven_day_sonnet": _window(5.0, None),
            "model_scoped": [
                {"display_name": "Fable", **_window(12, "2026-12-01T09:00:00")},
                {"display_name": "Haiku", **_window(None)},
                _window(50),  # a model's window that names no model
                "not a window",
            ],
            "extra_usage": {
                "is_enabled": True, "monthly_limit": 5000, "used_credits": 1250,
                "utilization": None, "currency": "usd",
            },
        }),
    )
    assert claude_usage() == {
        "installed": True,
        "plan": "max",
        "available": True,
        "limits": [
            _row("Current session", 23),
            _row("Current week (all models)", 41, 1796115600),
            _row("Current week (Sonnet only)", 5, None),
            _row("Current week (Fable)", 12, 1796115600),
        ],
        "credits": {"currency": "USD", "used": 1250, "limit": 5000, "percent": 25},
    }
    asked = fake_claude.asked()
    assert asked["request"]["type"] == "control_request"
    assert asked["request"]["request"] == {"subtype": "get_usage", "skip_behaviors": True}
    for flag in ("--print", "--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in asked["argv"]
    assert asked["env"] == {"ANTHROPIC_API_KEY": None, "CLAUDE_CODE_OAUTH_TOKEN": _PANEL_TOKEN}
    assert not pid_alive(asked["pid"])


_SESSION = {"five_hour": _window(8)}
_SESSION_ROW = [_row("Current session", 8)]


def test_a_reply_after_a_carriage_return_progress_message_is_read(
    fake_claude: _FakeClaude,
) -> None:
    """A progress message on stderr that a bare CR ends is a line of its own.

    Read up to line feeds only, it was the start of the reply's line,
    which then was no JSON, and the ask waited out its timeout.
    """
    fake_claude.answers(_usage("max", _SESSION), progress=["Initializing...\r"])
    assert claude_usage()["limits"] == _SESSION_ROW


@pytest.mark.parametrize(
    ("plan", "limits", "rows", "credits"),
    (
        # A plan without a Sonnet row, windows it does not have, and no credits.
        ("pro", {**_SESSION, "seven_day": None, "seven_day_sonnet": _window(3)},
         _SESSION_ROW, None),
        # A login whose plan the CLI does not name keeps the Sonnet row.
        (None, {"seven_day_sonnet": _window(3, "garbage")},
         [_row("Current week (Sonnet only)", 3, None)], None),
        # Windows that are not windows have no row.
        ("team", {"five_hour": 7, "seven_day": _window(True), "seven_day_sonnet": _window("9"),
                  "model_scoped": "none"}, [], None),
        ("max", {"five_hour": _window(float("nan"))}, [], None),
        # Nor is an integer past the largest float a share or an amount: the rest stands.
        ("max", {**_SESSION, "seven_day": _window(10**500)}, _SESSION_ROW, None),
        ("team", {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": 10**500,
                                              "used_credits": 420, "utilization": 10**500}},
         _SESSION_ROW, {"currency": "USD", "used": 420, "limit": None, "percent": None}),
        ("team", {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": 1,
                                              "used_credits": 10**308}},
         _SESSION_ROW, {"currency": "USD", "used": 10**308, "limit": 1, "percent": 100}),
        # Usage credits: off, not an object, and on a login whose plan the CLI does not name.
        ("max", {**_SESSION, "extra_usage": {"is_enabled": False, "monthly_limit": 100}},
         _SESSION_ROW, None),
        ("max", {**_SESSION, "extra_usage": "on"}, _SESSION_ROW, None),
        (None, {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": 100,
                                            "used_credits": 10}}, _SESSION_ROW, None),
        # Without a monthly limit a seat has its spend and no word on a limit (its
        # organisation may have one), or no row when the CLI names no spend; a personal
        # plan's credits are unlimited, whatever was spent.
        ("team", {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": None,
                                              "used_credits": 420, "currency": "dollars"}},
         _SESSION_ROW, {"currency": "USD", "used": 420, "limit": None, "percent": None}),
        ("enterprise", {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": None,
                                                    "used_credits": None}}, _SESSION_ROW, None),
        ("max", {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": None,
                                             "used_credits": 420, "currency": None}},
         _SESSION_ROW, {"currency": "USD", "used": None, "limit": None, "percent": None}),
        # With a monthly limit: no row without a spend, else the share of the limit spent.
        ("enterprise", {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": 100,
                                                    "used_credits": None}}, _SESSION_ROW, None),
        ("max", {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": 100,
                                             "used_credits": 250, "currency": "EUR"}},
         _SESSION_ROW, {"currency": "EUR", "used": 250, "limit": 100, "percent": 100}),
        ("max", {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": 0,
                                             "used_credits": 0}},
         _SESSION_ROW, {"currency": "USD", "used": 0, "limit": 0, "percent": 100}),
        ("max", {**_SESSION, "extra_usage": {"is_enabled": True, "monthly_limit": 1000,
                                             "used_credits": 10, "utilization": 37.9}},
         _SESSION_ROW, {"currency": "USD", "used": 10, "limit": 1000, "percent": 37}),
    ),
)
def test_the_report_follows_the_shape_of_the_answer(
    fake_claude: _FakeClaude, plan: str | None, limits: dict[str, Any],
    rows: list[dict[str, Any]], credits: dict[str, Any] | None,
) -> None:
    """Rows and credits are Claude Code's own, whatever the answer leaves out."""
    fake_claude.answers(_usage(plan, limits))
    assert claude_usage() == {
        "installed": True, "plan": plan or "", "available": True, "limits": rows,
        "credits": credits,
    }


def test_a_login_without_plan_limits_is_not_an_error(fake_claude: _FakeClaude) -> None:
    """An API-key login: no rows, no error, and the CLI's ``rate_limits`` is not read."""
    fake_claude.answers(_usage(None, None, available=False))
    assert claude_usage() == {
        "installed": True, "plan": "", "available": False, "limits": [], "credits": None,
    }


@pytest.mark.parametrize(
    ("lines", "refusal", "error"),
    [
        # The usage service did not answer the CLI.
        ([_usage("max", None)], None, "could not read the plan's usage"),
        # A CLI that does not know the request, and one that answers it with no payload.
        ([_response(subtype="error", error="Unsupported control request subtype: get_usage")],
         None, "cannot report the plan's usage: Unsupported control request subtype: get_usage"),
        ([_response(subtype="success", response=None)], None, "cannot report the plan's usage"),
        # A CLI that exits instead of answering: what it printed is the reason.
        ([], ["error: unknown option '--safe-mode'\n"],
         "(exit 1) reported no plan usage: error: unk"),
        ([], [], "reported no plan usage: (no output)"),
        # Lines a CR, a CRLF split over two reads and an LF end.
        ([], ["Loading\r", "\nStarting\r", "error: no login\n"],
         "reported no plan usage: Loading\nStarting\nerror: no login"),
    ],
)
def test_a_cli_that_does_not_report_is_an_error(
    fake_claude: _FakeClaude, lines: list[str], refusal: list[str] | None, error: str
) -> None:
    """Every failure of the CLI comes back as ``error``, with the CLI's own words."""
    if refusal is None:
        fake_claude.answers(*lines)
    else:
        fake_claude.answers(refusal=refusal)
    report = claude_usage()
    assert report["installed"] is True
    assert error in report["error"]
    assert "limits" not in report


@pytest.mark.parametrize("babbles", [False, True])
def test_a_cli_without_an_answer_is_ended_at_the_timeout(
    fake_claude: _FakeClaude, babbles: bool
) -> None:
    """No answer within the timeout, from a CLI that is silent or keeps printing: an error.

    The CLI does not outlive the call.  Nor does the reading of its output,
    which a process the CLI started in a session of its own (the kill does
    not reach it) keeps open: no thread and no descriptor is left waiting
    for that process to end.

    What the call left is what the call made: a thread that it started,
    itself or through one it started, and a pipe that was not open before.
    The threads and the descriptors of the whole process say something
    else in a process that ran other tests first: a request thread of an
    earlier test's loopback server ends during the call, with its socket,
    and the SDLC app's watch replaces its timer thread every second.
    """
    fake_claude.answers(holder=True, babbles=babbles)
    pipes, family = _pipes(), [threading.current_thread()]
    with Pause(threading.Thread.start.__code__, functools.partial(_started_by, family)):
        report = claude_usage(timeout=1.0)
    asked = fake_claude.asked()
    try:
        assert report == {
            "installed": True, "error": "`claude` did not report the plan's usage within 1s",
        }
        assert not pid_alive(asked["pid"])
        assert pid_alive(asked["holder"])
        assert not [thread for thread in family[1:] if thread.is_alive()]
        assert _pipes() <= pipes
    finally:
        os.kill(asked["holder"], signal.SIGKILL)


def test_a_thread_and_a_pipe_that_a_call_leaves_are_seen() -> None:
    """The watch of the test above sees what a call leaves: it cannot pass on nothing.

    A call that starts a thread which starts another, and opens a pipe: both
    threads are of the family and alive while they wait, and the two ends
    of the pipe are new while they are open.
    """
    release, started = threading.Event(), threading.Event()
    inner = threading.Thread(target=release.wait, daemon=True)

    def reads() -> None:
        inner.start()
        started.set()
        release.wait()

    outer = threading.Thread(target=reads, daemon=True)
    pipes, family = _pipes(), [threading.current_thread()]
    with Pause(threading.Thread.start.__code__, functools.partial(_started_by, family)):
        outer.start()
        ends = os.pipe()
        started.wait(30)
    try:
        assert [thread for thread in family[1:] if thread.is_alive()] == [outer, inner]
        assert set(ends) <= {descriptor for descriptor, _ in _pipes() - pipes}
    finally:
        release.set()
        for end in ends:
            os.close(end)
        outer.join()
        if started.is_set():
            inner.join()


def test_without_the_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No ``claude`` on PATH: ``installed`` is False with a reason."""
    monkeypatch.setenv("PATH", str(tmp_path))
    report = claude_usage()
    assert report["installed"] is False
    assert "not found on PATH" in report["error"]


def test_a_cli_that_cannot_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An executable the OS refuses to run is an error, not an exception."""
    (tmp_path / "claude").write_text("#!/nonexistent/interpreter\n")
    (tmp_path / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    report = claude_usage()
    assert report["installed"] is True
    assert "`claude` could not report the plan's usage: " in report["error"]


def test_get_claude_code_usage_command_answers_the_sender(fake_claude: _FakeClaude) -> None:
    """``getClaudeCodeUsage`` replies ``claudeCodeUsage`` stamped with the connId."""
    fake_claude.answers(_usage("pro", {"five_hour": _window(64), "seven_day": _window(10**500)}))
    server = _FakeServer()
    _CommandsMixin._HANDLERS["getClaudeCodeUsage"](server, {"connId": "c7"})
    msg = server.wait_for("claudeCodeUsage")
    assert msg["connId"] == "c7"
    assert msg["plan"] == "pro"
    assert msg["limits"] == [_row("Current session", 64)]
