# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for Codex subscription billing (``codex/`` models).

A fake ``codex`` on PATH records the credential variables a turn gives it
and answers ``login status`` and ``login --device-auth`` like the real
CLI (codex-cli 0.163: the status line on stderr, the device-code URL and
code on stdout).  The tests drive the real :class:`CodexModel`,
:func:`codex_auth_status`, :func:`codex_device_login`,
:func:`apply_config_to_env` and the daemon's ``getCodexStatus`` /
``startCodexLogin`` handlers — no mocks.

Unreachable without test doubles, documented rather than mocked: the
``OSError`` branches of :func:`codex_auth_status` and
:func:`codex_device_login` (a binary that exists but cannot be executed).
"""

import functools
import json
import os
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

# The singleton is read through the module at call time: some server tests
# replace ``kiss.core.config.DEFAULT_CONFIG`` with a fresh ``Config()``, and
# the adapters import it lazily, so a name bound at import time would patch
# an object the code under test no longer reads.
from kiss.core import config as config_module
from kiss.core import processes
from kiss.core.kiss_error import KISSError
from kiss.core.models import codex_model
from kiss.core.models.codex_model import (
    API_KEY_LOGIN_ERROR,
    SUBSCRIPTION_HINT,
    CodexModel,
    codex_auth_status,
    codex_cli_env,
    codex_device_login,
)
from kiss.core.user_config import API_KEY_ENV_VARS, DEFAULTS, apply_config_to_env, save_api_key
from kiss.server.commands import _CommandsMixin
from kiss.tests.conftest import install_cli_script, posix_only
from kiss.tests.server.pause import Pause, any_call

pytestmark = posix_only("the fake codex is a POSIX script")

FINAL_TEXT = "SUBSCRIPTION-OK"

# The fake ``codex``: ``login status`` prints $cfg[status] on stderr and
# exits per $cfg[status_exit]; ``login --device-auth`` waits
# $cfg[login_wait] seconds, prints the
# device-code banner (ANSI colored like the real CLI), then sleeps
# $cfg[login_sleep] and exits per $cfg[login_exit], after writing
# $cfg[stderr_noise_lines] log lines to stderr; after the banner it
# writes to each pipe a run without a newline and $cfg[late_noise_lines]
# lines, then creates the file $cfg[login_gate] + ".reached" and stays
# until the file $cfg[login_gate] exists (a minute at most) when one is
# named; ``exec`` records argv + the credential variables it sees, waits
# for the file $cfg[turn_gate] to exist when one is named, prints the
# events and exits per $cfg[turn_exit].
_FAKE_CODEX = """#!/usr/bin/env python3
import json, os, sys, pathlib, time
cfg = json.loads(pathlib.Path({cfg_path!r}).read_text())
seen = {{k: os.environ.get(k) for k in
        ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN")}}
if sys.argv[1:3] == ["login", "status"]:
    pathlib.Path({status_path!r}).write_text(json.dumps(seen))
    sys.stderr.write(cfg["status"] + "\\n")
    sys.exit(cfg.get("status_exit", 0))
if sys.argv[1:3] == ["login", "--device-auth"]:
    pathlib.Path({login_path!r}).write_text(json.dumps(seen))
    for i in range(cfg.get("stderr_noise_lines", 0)):
        sys.stderr.write("2026-10-26T20:45:33Z DEBUG codex_core::auth: polling %d\\n" % i)
    sys.stderr.flush()
    time.sleep(cfg.get("login_wait", 0))
    if cfg.get("login_banner", True):
        print("\\nWelcome to Codex [v\\x1b[90m0.163.0\\x1b[0m]\\n")
        print("1. Open this link in your browser and sign in to your account")
        print("   \\x1b[1mhttps://auth.openai.com/codex/device\\x1b[0m\\n")
        print("2. Enter this one-time code (expires in 15 minutes)")
        print("   \\x1b[1m2YCJ-GJHWN\\x1b[0m\\n", flush=True)
    else:
        sys.stderr.write("device code login is not available\\n")
    late = cfg.get("late_noise_lines", 0)
    for pipe in (sys.stdout, sys.stderr):
        pipe.write("." * (64 * late))
    for i in range(late):
        print("still waiting for the code to be entered %d" % i)
        sys.stderr.write("2026-10-26T20:45:34Z DEBUG codex_core::auth: late polling %d\\n" % i)
    sys.stdout.flush()
    gate = cfg.get("login_gate")
    if gate:
        pathlib.Path(gate + ".reached").touch()
        patience = time.monotonic() + 60
        while not os.path.exists(gate) and time.monotonic() < patience:
            time.sleep(0.01)
    time.sleep(cfg.get("login_sleep", 0))
    sys.exit(cfg.get("login_exit", 0))
prompt = sys.stdin.read()
pathlib.Path({record_path!r}).write_text(
    json.dumps({{"argv": sys.argv[1:], "prompt": prompt, "env": seen}}))
while cfg.get("turn_gate") and not os.path.exists(cfg["turn_gate"]):
    time.sleep(0.01)
for event in cfg["events"]:
    print(json.dumps(event), flush=True)
sys.exit(cfg.get("turn_exit", 0))
"""

_OK_EVENTS = [
    {"type": "thread.started", "thread_id": "t-1"},
    {"type": "item.completed", "item": {"type": "agent_message", "text": FINAL_TEXT}},
    {"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 2}},
]
_UNAUTHORIZED = {"type": "error", "message": "401 Unauthorized: not logged in"}


class _FakeCodex:
    """The fake CLI on PATH and the knobs that shape its answers."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        self.cfg_path = tmp_path / "fake-codex.json"
        self.record_path = tmp_path / "turn.json"
        self.status_path = tmp_path / "status-env.json"
        self.login_path = tmp_path / "login-env.json"
        self.configure()
        install_cli_script(
            bin_dir / "codex",
            _FAKE_CODEX.format(
                cfg_path=str(self.cfg_path),
                record_path=str(self.record_path),
                status_path=str(self.status_path),
                login_path=str(self.login_path),
            ),
        )
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    def configure(self, **cfg: Any) -> None:
        """Rewrite the fake's answers (``events``, ``turn_exit``, ``status``, ...)."""
        full: dict[str, Any] = {"events": _OK_EVENTS, "status": "Logged in using ChatGPT"}
        full.update(cfg)
        self.cfg_path.write_text(json.dumps(full))

    def turn(self) -> dict[str, Any]:
        """The last recorded ``exec`` turn (argv / prompt / env)."""
        turn: dict[str, Any] = json.loads(self.record_path.read_text())
        return turn

    def env_seen_by(self, path: Path) -> dict[str, Any]:
        """The credential variables one ``login`` invocation saw."""
        env: dict[str, Any] = json.loads(path.read_text())
        return env


@pytest.fixture
def fake_codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _FakeCodex:
    """A fake ``codex`` on PATH, API keys in the environment, switch on."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("CODEX_API_KEY", "sk-codex-test")
    monkeypatch.delenv("CODEX_ACCESS_TOKEN", raising=False)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "codex_use_subscription", True)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CODEX_ACCESS_TOKEN", "")
    return _FakeCodex(tmp_path, monkeypatch)


def _run_turn(tmp_path: Path) -> str:
    """Run one ``codex/`` turn through the real model and return its text."""
    model = CodexModel("codex/gpt-5.5", {"work_dir": str(tmp_path), "timeout": 30})
    model.conversation = [{"role": "user", "content": "say the word"}]
    text, _ = model.generate()
    return text


def _run_turn_collecting(tmp_path: Path, errors: list[BaseException]) -> None:
    """Thread target: run one turn and store the exception it raised in *errors*."""
    try:
        _run_turn(tmp_path)
    except Exception as e:  # noqa: BLE001
        errors.append(e)


def test_turn_hides_api_keys_and_passes_the_panel_token(
    fake_codex: _FakeCodex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch on: no API key reaches the CLI, the access token does."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CODEX_ACCESS_TOKEN", "codex-token-panel")
    assert _run_turn(tmp_path) == FINAL_TEXT
    env = fake_codex.turn()["env"]
    assert env["OPENAI_API_KEY"] is None
    assert env["CODEX_API_KEY"] is None
    assert env["CODEX_ACCESS_TOKEN"] == "codex-token-panel"
    # The daemon's own environment is untouched.
    assert os.environ["OPENAI_API_KEY"] == "sk-openai-test"


def test_turn_without_a_panel_token_sets_none(fake_codex: _FakeCodex, tmp_path: Path) -> None:
    """Switch on, no token: the CLI falls through to its own login."""
    assert _run_turn(tmp_path) == FINAL_TEXT
    assert fake_codex.turn()["env"] == {
        "OPENAI_API_KEY": None,
        "CODEX_API_KEY": None,
        "CODEX_ACCESS_TOKEN": None,
    }


def test_switch_off_inherits_the_environment(
    fake_codex: _FakeCodex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch off: the CLI sees the API keys and no injected token."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "codex_use_subscription", False)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CODEX_ACCESS_TOKEN", "codex-token-panel")
    assert codex_cli_env()["CODEX_API_KEY"] == "sk-codex-test"
    assert _run_turn(tmp_path) == FINAL_TEXT
    assert fake_codex.turn()["env"] == {
        "OPENAI_API_KEY": "sk-openai-test",
        "CODEX_API_KEY": "sk-codex-test",
        "CODEX_ACCESS_TOKEN": None,
    }


def test_switch_off_feeds_openai_api_key_to_the_cli(
    fake_codex: _FakeCodex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch off, no ``CODEX_API_KEY``: the CLI (which reads only that
    variable) gets the ``OPENAI_API_KEY`` from the environment, else the
    one from the settings panel."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "codex_use_subscription", False)
    monkeypatch.delenv("CODEX_API_KEY")
    assert _run_turn(tmp_path) == FINAL_TEXT
    assert fake_codex.turn()["env"]["CODEX_API_KEY"] == "sk-openai-test"
    assert "CODEX_API_KEY" not in os.environ

    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENAI_API_KEY", "sk-openai-panel")
    assert codex_cli_env()["CODEX_API_KEY"] == "sk-openai-panel"
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENAI_API_KEY", "")
    assert "CODEX_API_KEY" not in codex_cli_env()


def _write_auth_json(codex_home: Path, auth: dict) -> None:
    codex_home.mkdir(exist_ok=True)
    (codex_home / "auth.json").write_text(json.dumps(auth))


def test_api_key_login_is_refused_with_the_switch_on(
    fake_codex: _FakeCodex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CLI logged in with an API key (``auth.json`` under ``CODEX_HOME``)
    would bill per token: the turn is refused before the CLI starts.  A
    ChatGPT login passes; a file the CLI wrote before ``auth_mode`` existed
    is an API-key login whenever it holds a key (the CLI prefers the key
    over the tokens next to it); a logout mid-session (file gone) is seen
    at once; a configured ``CODEX_ACCESS_TOKEN`` outranks the saved key."""
    codex_home = tmp_path / "codex-home"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    _write_auth_json(codex_home, {"auth_mode": "apikey", "OPENAI_API_KEY": "sk-saved"})
    with pytest.raises(KISSError) as info:
        _run_turn(tmp_path)
    assert API_KEY_LOGIN_ERROR in str(info.value)
    assert SUBSCRIPTION_HINT in str(info.value)
    assert not fake_codex.record_path.exists(), "no turn must have run"

    _write_auth_json(codex_home, {"auth_mode": "chatgpt", "tokens": {"access_token": "t"}})
    assert _run_turn(tmp_path) == FINAL_TEXT
    _write_auth_json(codex_home, {"tokens": {"access_token": "t"}})
    assert _run_turn(tmp_path) == FINAL_TEXT
    _write_auth_json(codex_home, {"OPENAI_API_KEY": "sk-old", "tokens": {"access_token": "t"}})
    with pytest.raises(KISSError):
        _run_turn(tmp_path)
    (codex_home / "auth.json").write_text("not json")
    assert _run_turn(tmp_path) == FINAL_TEXT
    (codex_home / "auth.json").unlink()
    assert _run_turn(tmp_path) == FINAL_TEXT

    _write_auth_json(codex_home, {"auth_mode": "apikey", "OPENAI_API_KEY": "sk-saved"})
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CODEX_ACCESS_TOKEN", "codex-token-panel")
    assert _run_turn(tmp_path) == FINAL_TEXT
    assert fake_codex.turn()["env"]["CODEX_ACCESS_TOKEN"] == "codex-token-panel"


def test_api_key_login_is_fine_with_the_switch_off(
    fake_codex: _FakeCodex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch off: the user chose per-token billing, so the saved key runs."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "codex_use_subscription", False)
    codex_home = tmp_path / "codex-home"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    _write_auth_json(codex_home, {"auth_mode": "apikey", "OPENAI_API_KEY": "sk-saved"})
    assert _run_turn(tmp_path) == FINAL_TEXT


def test_turn_failure_names_the_cause_and_the_fix(fake_codex: _FakeCodex, tmp_path: Path) -> None:
    """An error event is surfaced with the subscription hint."""
    fake_codex.configure(events=[_UNAUTHORIZED], turn_exit=1)
    with pytest.raises(KISSError) as info:
        _run_turn(tmp_path)
    assert "401 Unauthorized" in str(info.value)
    assert SUBSCRIPTION_HINT in str(info.value)
    assert str(info.value).count("KISS Error:") == 1


def test_turn_failure_with_the_switch_off_has_no_hint(
    fake_codex: _FakeCodex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "codex_use_subscription", False)
    fake_codex.configure(events=[_UNAUTHORIZED], turn_exit=1)
    with pytest.raises(KISSError) as info:
        _run_turn(tmp_path)
    assert "401 Unauthorized" in str(info.value)
    assert SUBSCRIPTION_HINT not in str(info.value)


def test_hint_follows_the_switch_the_turn_was_launched_with(
    fake_codex: _FakeCodex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The switch is read once per turn: a settings flip while ``codex exec``
    runs must not change whether the failure carries the hint (the turn ran
    without the API keys, so the hint is what explains the 401)."""
    gate = tmp_path / "gate"
    fake_codex.configure(events=[_UNAUTHORIZED], turn_exit=1, turn_gate=str(gate))
    errors: list[BaseException] = []
    worker = threading.Thread(target=_run_turn_collecting, args=(tmp_path, errors))
    worker.start()
    deadline = time.monotonic() + 10
    while not fake_codex.record_path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert fake_codex.record_path.exists(), "the fake codex never started"
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "codex_use_subscription", False)
    gate.touch()
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], KISSError)
    assert "401 Unauthorized" in str(errors[0])
    assert SUBSCRIPTION_HINT in str(errors[0])


@pytest.mark.parametrize(
    "line,method",
    [
        ("Logged in using ChatGPT", "chatgpt"),
        ("Logged in using an API key - sk-proj-***ABCDE", "api_key"),
        ("Logged in using access token", "access_token"),
        ("Logged in using personal access token", "access_token"),
        ("Logged in using workload identity", "workload_identity"),
        ("Logged in using Amazon Bedrock (profile: x)", "bedrock"),
    ],
)
def test_auth_status_maps_the_cli_line(fake_codex: _FakeCodex, line: str, method: str) -> None:
    """Every ``codex login status`` answer maps to the panel's authMethod."""
    fake_codex.configure(status=line)
    status = codex_auth_status()
    assert status["installed"] is True
    assert status["loggedIn"] is True
    assert status["authMethod"] == method
    assert status["detail"] == line
    assert "error" not in status


def test_auth_status_runs_in_the_stripped_env(
    fake_codex: _FakeCodex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The status reflects what a turn would see: no API keys, the token."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CODEX_ACCESS_TOKEN", "codex-token-panel")
    status = codex_auth_status()
    assert status["useSubscription"] is True
    assert status["hasToken"] is True
    assert fake_codex.env_seen_by(fake_codex.status_path) == {
        "OPENAI_API_KEY": None,
        "CODEX_API_KEY": None,
        "CODEX_ACCESS_TOKEN": "codex-token-panel",
    }


def test_auth_status_with_the_switch_off_sees_the_api_key(
    fake_codex: _FakeCodex, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "codex_use_subscription", False)
    status = codex_auth_status()
    assert status["useSubscription"] is False
    assert status["hasToken"] is False
    assert fake_codex.env_seen_by(fake_codex.status_path)["CODEX_API_KEY"] == "sk-codex-test"


def test_auth_status_not_logged_in(fake_codex: _FakeCodex) -> None:
    fake_codex.configure(status="Not logged in", status_exit=1)
    status = codex_auth_status()
    assert status["installed"] is True
    assert status["loggedIn"] is False
    assert status["authMethod"] == "none"
    assert "error" not in status


def test_auth_status_unknown_answer_reports_an_error(fake_codex: _FakeCodex) -> None:
    fake_codex.configure(status="Error checking login status: invalid ID token", status_exit=1)
    status = codex_auth_status()
    assert status["loggedIn"] is False
    assert "exit 1" in status["error"]
    assert "invalid ID token" in status["error"]


def test_auth_status_without_the_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No ``codex`` anywhere: installed is False and the panel says so."""
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("kiss.core.models.codex_model._UI_CANDIDATE_PATHS", ())
    status = codex_auth_status()
    assert status["installed"] is False
    assert "not found" in status["error"]
    assert codex_device_login()["error"].startswith("Codex CLI")


def test_auth_status_when_the_cli_hangs(
    fake_codex: _FakeCodex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timeout is an error, not an exception."""
    hanging = fake_codex.cfg_path.parent / "bin" / "codex"
    hanging.write_text("#!/bin/sh\nsleep 30\n")
    status = codex_auth_status(timeout=0.5)
    assert status["installed"] is True
    assert "timed out" in status["error"]


@pytest.mark.parametrize("setting", ["codex_use_subscription", "CODEX_ACCESS_TOKEN"])
def test_auth_status_names_the_settings_it_probed_with(
    fake_codex: _FakeCodex, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, setting: str
) -> None:
    """A settings save while the CLI is being located does not split the answer.

    The switch and the token were read for the answer first and again,
    once the CLI was found, for the environment of the probe: a save in
    between made the panel show one setting beside the login state of
    the other, and the advice that goes with the wrong one (audit C4-5).
    The token is saved as the panel saves it (:func:`save_api_key`, into
    a store of the test's own), which puts it in ``os.environ``: a probe
    whose environment was copied after the save had the token the answer
    said was not there (review C4-R1).
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KISS_HOME", str(tmp_path / ".kiss"))
    # What the save changes is put back with the test: its variable, and
    # the settings it re-reads from the environment.
    monkeypatch.setenv("CODEX_ACCESS_TOKEN", "")
    monkeypatch.delenv("CODEX_ACCESS_TOKEN")
    for key in API_KEY_ENV_VARS:
        monkeypatch.setattr(
            config_module.DEFAULT_CONFIG, key, getattr(config_module.DEFAULT_CONFIG, key)
        )

    def save_while_locating(frame: FrameType, event: str, arg: Any) -> None:
        if event == "call" and frame.f_code is codex_model.find_codex_executable.__code__:
            sys.setprofile(None)
            if setting == "CODEX_ACCESS_TOKEN":
                save_api_key("CODEX_ACCESS_TOKEN", "codex-token-panel")
            else:
                monkeypatch.setattr(config_module.DEFAULT_CONFIG, setting, False)

    sys.setprofile(save_while_locating)
    try:
        status = codex_auth_status()
    finally:
        sys.setprofile(None)
    assert getattr(config_module.DEFAULT_CONFIG, setting) in (False, "codex-token-panel")
    probed = fake_codex.env_seen_by(fake_codex.status_path)
    assert status["useSubscription"] is (probed["CODEX_API_KEY"] is None)
    assert status["hasToken"] is (probed["CODEX_ACCESS_TOKEN"] is not None)


def test_device_login_returns_the_url_and_code_and_leaves_the_cli_polling(
    fake_codex: _FakeCodex,
) -> None:
    """The banner's URL and code come back at once while the CLI (polling
    OpenAI in the real world) keeps running, reaped by a daemon thread
    when it exits; no API key is involved."""
    # The CLI lingers well past what spawning and reading its banner
    # take on a loaded machine (0.5 s was exceeded under the full suite).
    fake_codex.configure(login_sleep=2.0)
    started = time.monotonic()
    prompt = codex_device_login()
    assert prompt == {"url": "https://auth.openai.com/codex/device", "code": "2YCJ-GJHWN"}
    assert time.monotonic() - started < 2.0, "must return before the CLI exits"
    reaper = [t for t in threading.enumerate() if t.name == "codex-device-login"]
    assert len(reaper) == 1 and reaper[0].daemon
    reaper[0].join(10)
    assert not reaper[0].is_alive()
    assert fake_codex.env_seen_by(fake_codex.login_path)["CODEX_API_KEY"] is None


def test_device_login_survives_a_cli_that_floods_stderr_first(fake_codex: _FakeCodex) -> None:
    """A CLI that logs more than a pipe holds (64 KiB) before the banner still logs in.

    Nothing read stderr while stdout was scanned for the code, so such a
    CLI blocked on its full stderr pipe and never printed the banner:
    the login "timed out" every time.
    """
    fake_codex.configure(stderr_noise_lines=4000)  # about 230 KiB
    prompt = codex_device_login(timeout=5)
    assert prompt == {"url": "https://auth.openai.com/codex/device", "code": "2YCJ-GJHWN"}
    reaper = [t for t in threading.enumerate() if t.name == "codex-device-login"]
    assert len(reaper) == 1
    reaper[0].join(10)
    assert not reaper[0].is_alive()


def _login_cli() -> "subprocess.Popen[str]":
    """The CLI of the device login in flight."""
    login = codex_model._device_login
    assert login is not None
    return login[1]


def _wait_for(path: Path) -> None:
    """Wait until the fake CLI has created *path*."""
    patience = time.monotonic() + 30
    while not path.exists():
        assert time.monotonic() < patience, f"the fake codex never created {path.name}"
        time.sleep(0.01)


def _login_into(answers: list[dict[str, Any]], timeout: float) -> None:
    """Thread target: run one device login and store its answer in *answers*."""
    answers.append(codex_device_login(timeout=timeout))


def _end_device_login() -> None:
    """Kill the CLI of the current device login, if any, and join its finisher."""
    login = codex_model._device_login
    if login is not None and login[1].poll() is None:
        processes.kill_process_tree(login[1])
    for thread in threading.enumerate():
        if thread.name == "codex-device-login":
            thread.join(10)
            assert not thread.is_alive()


@pytest.mark.parametrize("failing_start", [1, 2, 3])
def test_device_login_ends_the_cli_when_a_thread_cannot_start(
    fake_codex: _FakeCodex, failing_start: int
) -> None:
    """A ``Thread.start`` that fails (no thread left) after the CLI was
    spawned, whether a reader's (1, 2) or the finisher's (3), ends the
    CLI nobody would read or reap, and the sheet gets an ``error``
    answer rather than an exception."""
    fake_codex.configure(login_sleep=30)
    spawned: list[subprocess.Popen[str]] = []
    starts = 0

    def fail_the_start(frame: FrameType, event: str, arg: Any) -> None:
        nonlocal starts
        if event == "return" and frame.f_code is processes.popen_process_group.__code__:
            spawned.append(arg)
        elif (
            event == "call"
            and frame.f_code is threading.Thread.start.__code__
            and frame.f_back is not None
            and frame.f_back.f_code is codex_device_login.__code__
        ):
            starts += 1
            if starts == failing_start:
                sys.setprofile(None)
                raise RuntimeError("can't start new thread")

    sys.setprofile(fail_the_start)
    try:
        result = codex_device_login()
    except RuntimeError as e:
        result = {"raised": str(e)}
    finally:
        sys.setprofile(None)
    (cli,) = spawned
    try:
        assert "can't start new thread" in result.get("error", ""), result
        assert cli.poll() is not None, "the CLI nobody watches must be ended"
        assert codex_model._device_login is None
    finally:
        if cli.poll() is None:
            processes.kill_process_tree(cli)
            cli.wait()
        _end_device_login()


def test_device_login_without_a_banner_is_an_error(fake_codex: _FakeCodex) -> None:
    fake_codex.configure(login_banner=False, login_exit=1)
    result = codex_device_login()
    assert "printed no login code" in result["error"]
    assert "device code login is not available" in result["error"]


def test_device_login_that_prints_nothing_times_out(fake_codex: _FakeCodex) -> None:
    hanging = fake_codex.cfg_path.parent / "bin" / "codex"
    hanging.write_text("#!/bin/sh\nsleep 30\n")
    result = codex_device_login(timeout=0.5)
    assert "printed no login code" in result["error"]
    assert "(no output)" in result["error"]


def test_device_login_whose_code_ran_out_starts_a_new_one(
    fake_codex: _FakeCodex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A code is handed out while it is good, and its CLI is ended once it has run out.

    A CLI that hung after it printed its code stayed the login in flight
    for as long as it lived: every later click was answered with the
    dead code and no new login could start (audit C4-2).
    """
    monkeypatch.setattr(codex_model, "_DEVICE_CODE_SECONDS", 2.0)
    monkeypatch.setattr(codex_model, "_DEVICE_LOGIN_EXIT_GRACE_SECONDS", 0.5)
    fake_codex.configure(login_sleep=30)
    try:
        prompt = codex_device_login()
        hung = _login_cli()
        fake_codex.login_path.unlink()
        assert codex_device_login() == prompt
        assert not fake_codex.login_path.exists(), "a code still good was not shared"
        time.sleep(2.0)
        assert codex_device_login() == prompt  # the fake prints the same code every time
        assert fake_codex.login_path.exists(), "the code that ran out was handed out again"
        fresh = _login_cli()
        hung.wait(10)  # ended by its finisher, which leaves the new login alone
        assert _login_cli() is fresh
    finally:
        _end_device_login()


def test_device_login_asked_for_during_another_keeps_its_own_deadline(
    fake_codex: _FakeCodex, tmp_path: Path
) -> None:
    """A login asked for while another is starting ends at its own timeout.

    It waited for the other to end, however long that took, and then
    started a CLI with a whole timeout of its own: of two clicks on a
    silent CLI the second was answered after twice the timeout, later
    than a machine link waits for the answer (audit C4-3).
    """
    gate = tmp_path / "login-gate"
    fake_codex.configure(login_banner=False, login_gate=str(gate), login_exit=1)
    first: list[dict[str, Any]] = []
    starter = threading.Thread(target=_login_into, args=(first, 8.0), daemon=True)
    starter.start()
    try:
        _wait_for(Path(f"{gate}.reached"))  # the first CLI runs, silent
        fake_codex.login_path.unlink()
        second = codex_device_login(timeout=0.3)
        assert starter.is_alive(), "the second login waited for the first to give up"
        assert "printed no login code within 0.3s" in second["error"]
        assert not fake_codex.login_path.exists(), "a second CLI was started"
    finally:
        gate.touch()
        starter.join(20)
    assert "device code login is not available" in first[0]["error"]


def test_device_login_with_no_time_left_starts_no_cli(fake_codex: _FakeCodex) -> None:
    """A login asked for with no time left starts no CLI; a code that is out is still given.

    The time left was looked at only once a CLI and its two readers were
    started: with none left the CLI was killed before it could print its
    code, and the call waited up to five seconds more for its stderr
    (review C4-R2).
    """
    fake_codex.configure(login_sleep=30)
    try:
        late = codex_device_login(timeout=0)
        assert late["error"].endswith("within 0s: no time was left to start it")
        assert not fake_codex.login_path.exists(), "a CLI was started with no time to answer"
        prompt = codex_device_login()
        assert "code" in prompt and codex_device_login(timeout=0) == prompt
    finally:
        _end_device_login()


def test_device_login_whose_time_went_into_the_environment_starts_no_cli(
    fake_codex: _FakeCodex,
) -> None:
    """The CLI's environment is made before the last look at the time left (review C4-RR1).

    It was made after it, as the CLI was started: a call whose time ran
    out meanwhile started a CLI and killed it at once.
    """
    late: list[dict[str, Any]] = []
    caller = threading.Thread(target=_login_into, args=(late, 0.3), daemon=True)
    with Pause(codex_model.codex_cli_env.__code__, any_call) as preparing:
        caller.start()
        assert preparing.paused.wait(10)
        time.sleep(0.4)
        preparing.release()
        caller.join(20)
    assert late[0]["error"].endswith("within 0.3s: no time was left to start it")
    assert not fake_codex.login_path.exists(), "a CLI was started with no time to answer"


def _waits_for_the_code(caller: threading.Thread, frame_locals: dict[str, Any]) -> bool:
    """Match the one wait of *caller* that has a timeout: a login's, for its reader's signal."""
    return threading.current_thread() is caller and frame_locals.get("timeout") is not None


@pytest.mark.parametrize(("timeout", "banner_after"), [(3.0, 0.0), (0.3, 1.0)])
def test_device_login_code_is_in_time_by_when_the_cli_printed_it(
    fake_codex: _FakeCodex, tmp_path: Path, timeout: float, banner_after: float
) -> None:
    """A code counts by when it was read, not by when the call got to look (review C4-RR2).

    A call kept from running until its reader had the code took a code
    printed after its time was up: the wait for an event that is set
    succeeds whatever time is left.  A code printed in time is still
    taken by a call that wakes late.
    """
    gate = tmp_path / "login-gate"
    fake_codex.configure(login_wait=banner_after, login_gate=str(gate), login_sleep=30)
    answers: list[dict[str, Any]] = []
    caller = threading.Thread(target=_login_into, args=(answers, timeout), daemon=True)
    waits = functools.partial(_waits_for_the_code, caller)
    try:
        with Pause(threading.Event.wait.__code__, waits) as waiting:
            started = time.monotonic()
            caller.start()
            assert waiting.paused.wait(10)
            _wait_for(Path(f"{gate}.reached"))  # the code is printed
            # Its reader has it by now, and the call's time is up.
            time.sleep(max(0.5, started + timeout + 0.1 - time.monotonic()))
            waiting.release()
            caller.join(20)
        if banner_after < timeout:
            assert answers[0]["code"] == "2YCJ-GJHWN"
        else:
            assert f"printed no login code within {timeout:g}s" in answers[0]["error"]
    finally:
        gate.touch()
        _end_device_login()


def test_device_login_reads_what_a_polling_cli_prints_without_keeping_it(
    fake_codex: _FakeCodex, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """What the CLI prints after its code is read, so it cannot block, and not kept.

    Every line of both pipes was stored for as long as the CLI lived,
    the stdout ones in a queue nobody took from any more, and a run
    without a newline is one line however long (audit C4-4).
    """
    gate = tmp_path / "login-gate"
    lines = 50_000  # with the run before them over 5 MiB a pipe, 80 times what one holds
    fake_codex.configure(late_noise_lines=lines, login_gate=str(gate), login_exit=1)
    tracemalloc.start()
    try:
        with caplog.at_level("WARNING", logger="kiss.core.models.codex_model"):
            assert codex_device_login() == {
                "url": "https://auth.openai.com/codex/device",
                "code": "2YCJ-GJHWN",
            }
            _wait_for(Path(f"{gate}.reached"))  # written out: both pipes were read
            peak = tracemalloc.get_traced_memory()[1]
            cli = _login_cli()  # while the gate holds it: its finisher forgets one that exited
            gate.touch()
            cli.wait(10)
            _end_device_login()
    finally:
        tracemalloc.stop()
        gate.touch()
        _end_device_login()
    assert peak < 2 << 20, f"{peak} bytes held for output nobody reads"
    (failure,) = [r.getMessage() for r in caplog.records if "--device-auth exited" in r.msg]
    assert failure.endswith(f"late polling {lines - 1}"), "the last lines say why a CLI failed"
    assert len(failure) < 4096


def test_apply_config_to_env_mirrors_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stored switch reaches ``DEFAULT_CONFIG``; a missing key means the default."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "codex_use_subscription", True)
    apply_config_to_env({"max_budget": 1.0, "codex_use_subscription": False})
    assert config_module.DEFAULT_CONFIG.codex_use_subscription is False
    apply_config_to_env({"max_budget": 1.0})
    assert config_module.DEFAULT_CONFIG.codex_use_subscription is DEFAULTS[
        "codex_use_subscription"
    ]
    assert DEFAULTS["codex_use_subscription"] is True


class _FakePrinter:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def broadcast(self, msg: dict[str, Any]) -> None:
        with self.lock:
            self.messages.append(msg)


class _FakeServer(_CommandsMixin):
    def __init__(self) -> None:
        self.printer: Any = _FakePrinter()
        self.work_dir = "/tmp"
        self._state_lock = threading.RLock()

    def wait_for(self, event_type: str, count: int = 1, timeout: float = 20.0) -> dict[str, Any]:
        """The *count*-th event of *event_type*, waiting for it to arrive."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.printer.lock:
                found = [m for m in self.printer.messages if m.get("type") == event_type]
            if len(found) >= count:
                return dict(found[count - 1])
            time.sleep(0.02)
        raise AssertionError(f"no {event_type} event #{count} within {timeout}s")


def test_get_codex_status_command_answers_the_sender(fake_codex: _FakeCodex) -> None:
    """``getCodexStatus`` replies ``codexStatus`` stamped with the connId."""
    assert "getCodexStatus" in _CommandsMixin._HANDLERS
    server = _FakeServer()
    server._cmd_get_codex_status({"connId": "c7"})
    msg = server.wait_for("codexStatus")
    assert msg["connId"] == "c7"
    assert msg["loggedIn"] is True
    assert msg["authMethod"] == "chatgpt"
    assert msg["useSubscription"] is True

    server = _FakeServer()
    server._cmd_get_codex_status({})
    assert "connId" not in server.wait_for("codexStatus")


def test_start_codex_login_command_replies_with_the_prompt(fake_codex: _FakeCodex) -> None:
    """``startCodexLogin`` replies ``codexLogin`` with the URL and code; the
    panel then polls ``getCodexStatus``, which reports the finished login."""
    assert "startCodexLogin" in _CommandsMixin._HANDLERS
    fake_codex.configure(login_sleep=0.3, status="Not logged in", status_exit=1)
    server = _FakeServer()
    server._cmd_start_codex_login({"connId": "c9"})
    login = server.wait_for("codexLogin")
    assert login["connId"] == "c9"
    assert login["code"] == "2YCJ-GJHWN"
    assert login["url"] == "https://auth.openai.com/codex/device"
    server._cmd_get_codex_status({"connId": "c9"})
    assert server.wait_for("codexStatus")["loggedIn"] is False
    # The login completed: the user's auth.json now holds the ChatGPT login.
    fake_codex.configure(status="Logged in using ChatGPT")
    server._cmd_get_codex_status({"connId": "c9"})
    status = server.wait_for("codexStatus", count=2)
    assert status["connId"] == "c9"
    assert status["authMethod"] == "chatgpt"
    for reaper in threading.enumerate():
        if reaper.name == "codex-device-login":
            reaper.join(10)


def test_start_codex_login_command_reports_a_failure(fake_codex: _FakeCodex) -> None:
    fake_codex.configure(login_banner=False, login_exit=2)
    server = _FakeServer()
    server._cmd_start_codex_login({"connId": "c1"})
    login = server.wait_for("codexLogin")
    assert "printed no login code" in login["error"]
    assert "url" not in login
