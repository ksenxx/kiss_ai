# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for Claude Code subscription billing (``cc/`` models).

A fake ``claude`` executable on PATH records the environment every turn
runs in and answers ``claude auth status``; the tests drive the real
:class:`~kiss.core.models.claude_code_model.ClaudeCodeModel`, the
settings plumbing (``apply_config_to_env``) and the daemon's
``getClaudeCodeStatus`` handler against it.

Covered:

* With the switch on (the default) a turn's CLI sees neither
  ``ANTHROPIC_API_KEY`` nor ``ANTHROPIC_AUTH_TOKEN`` and does see the
  panel's ``CLAUDE_CODE_OAUTH_TOKEN``; off, it inherits the daemon's
  environment unchanged.
* A not-logged-in failure names the CLI's own message and, with the
  switch on, how to fix it; a failure without a result text keeps the
  plain exit error.
* ``claude_auth_status`` reports the CLI's JSON, a missing CLI, a CLI
  that fails to start, and a non-JSON answer — and runs in the same
  stripped environment as a turn.
* ``apply_config_to_env`` mirrors the stored switch into
  ``DEFAULT_CONFIG``.
* ``getClaudeCodeStatus`` answers a conn-scoped ``claudeCodeStatus``.

Run::

    uv run pytest src/kiss/tests/core/test_claude_code_subscription.py -v
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import pytest

# The singleton is read through the module at call time: some server tests
# replace ``kiss.core.config.DEFAULT_CONFIG`` with a fresh ``Config()``, and
# the adapters import it lazily, so a name bound at import time would patch
# an object the code under test no longer reads.
from kiss.core import config as config_module
from kiss.core.kiss_error import KISSError
from kiss.core.models.claude_code_model import (
    SUBSCRIPTION_HINT,
    ClaudeCodeModel,
    claude_auth_status,
    claude_subscription_env,
)
from kiss.core.models.model import _CLIProcess, environ_without
from kiss.core.user_config import DEFAULTS, apply_config_to_env
from kiss.server.commands import _CommandsMixin
from kiss.tests.conftest import install_cli_script, posix_only
from kiss.tests.server.pause import Pause

pytestmark = posix_only("the fake claude is a POSIX script")

FINAL_TEXT = "SUBSCRIPTION-OK"
_PANEL_TOKEN = "sk-ant-oat01-panel"

# The fake ``claude``: ``auth status`` prints the JSON in $FAKE_AUTH_JSON
# (exit per $FAKE_AUTH_EXIT) plus whether it saw an API key; any other
# invocation records argv + the credential variables it sees, waits for
# the file $cfg[turn_gate] to exist when one is named, then prints the
# turn in $FAKE_EVENTS_FILE and exits per $FAKE_TURN_EXIT.
_FAKE_CLAUDE = """#!/usr/bin/env python3
import json, os, sys, pathlib, time
cfg = json.loads(pathlib.Path({cfg_path!r}).read_text())
seen = {{k: os.environ.get(k) for k in
        ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")}}
if sys.argv[1:3] == ["auth", "status"]:
    if cfg.get("auth_raw") is not None:
        sys.stdout.write(cfg["auth_raw"])
    else:
        print(json.dumps({{**cfg["auth"], "sawApiKey": seen["ANTHROPIC_API_KEY"] is not None}}))
    sys.exit(cfg.get("auth_exit", 0))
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
    {"type": "assistant", "message": {"content": [{"type": "text", "text": FINAL_TEXT}]}},
    {"type": "result", "result": FINAL_TEXT, "usage": {"input_tokens": 3, "output_tokens": 2}},
]
_LOGIN_FAILURE = "Not logged in · Please run /login"
_LOGGED_IN = {
    "loggedIn": True,
    "authMethod": "claude.ai",
    "subscriptionType": "max",
    "email": "me@example.com",
}


class _FakeClaude:
    """The fake CLI on PATH and the knobs that shape its answers."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        self.cfg_path = tmp_path / "fake-claude.json"
        self.record_path = tmp_path / "turn.json"
        self.configure()
        install_cli_script(
            bin_dir / "claude",
            _FAKE_CLAUDE.format(
                cfg_path=str(self.cfg_path), record_path=str(self.record_path)
            ),
        )
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    def configure(self, **cfg: Any) -> None:
        """Rewrite the fake's answers (``events``, ``turn_exit``, ``auth``, ...)."""
        full: dict[str, Any] = {"events": _OK_EVENTS, "auth": _LOGGED_IN}
        full.update(cfg)
        self.cfg_path.write_text(json.dumps(full))

    def turn(self) -> dict[str, Any]:
        """The last recorded turn (argv / prompt / env)."""
        turn: dict[str, Any] = json.loads(self.record_path.read_text())
        return turn


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _FakeClaude:
    """A fake ``claude`` on PATH, API keys in the environment, switch on."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-test")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "bearer-test")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", True)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CLAUDE_CODE_OAUTH_TOKEN", "")
    return _FakeClaude(tmp_path, monkeypatch)


def _run_turn(tmp_path: Path) -> str:
    """Run one ``cc/`` turn through the real model and return its text."""
    model = ClaudeCodeModel("cc/sonnet", {"work_dir": str(tmp_path), "timeout": 30})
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
    fake_claude: _FakeClaude, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch on: no API key reaches the CLI, the setup-token does."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CLAUDE_CODE_OAUTH_TOKEN", _PANEL_TOKEN)
    assert _run_turn(tmp_path) == FINAL_TEXT
    env = fake_claude.turn()["env"]
    assert env["ANTHROPIC_API_KEY"] is None
    assert env["ANTHROPIC_AUTH_TOKEN"] is None
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == _PANEL_TOKEN
    # The daemon's own environment is untouched.
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-api-test"


def test_turn_without_a_panel_token_sets_none(
    fake_claude: _FakeClaude, tmp_path: Path
) -> None:
    """Switch on, no token: the CLI falls through to its own login."""
    assert _run_turn(tmp_path) == FINAL_TEXT
    env = fake_claude.turn()["env"]
    assert env == {
        "ANTHROPIC_API_KEY": None,
        "ANTHROPIC_AUTH_TOKEN": None,
        "CLAUDE_CODE_OAUTH_TOKEN": None,
    }


def test_switch_off_inherits_the_environment(
    fake_claude: _FakeClaude, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch off: the CLI sees the API key and no injected token."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", False)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CLAUDE_CODE_OAUTH_TOKEN", _PANEL_TOKEN)
    assert claude_subscription_env() is None
    assert _run_turn(tmp_path) == FINAL_TEXT
    env = fake_claude.turn()["env"]
    assert env["ANTHROPIC_API_KEY"] == "sk-ant-api-test"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "bearer-test"
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] is None


def test_login_failure_names_the_cause_and_the_fix(
    fake_claude: _FakeClaude, tmp_path: Path
) -> None:
    """A not-logged-in result is surfaced with the subscription hint."""
    fake_claude.configure(
        events=[{"type": "result", "is_error": True, "result": _LOGIN_FAILURE}],
        turn_exit=1,
    )
    with pytest.raises(KISSError) as info:
        _run_turn(tmp_path)
    message = str(info.value)
    assert "exit 1" in message
    assert _LOGIN_FAILURE in message
    assert SUBSCRIPTION_HINT in message
    assert message.count("KISS Error:") == 1


def test_login_failure_with_the_switch_off_has_no_hint(
    fake_claude: _FakeClaude, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Off, the CLI's message is shown but the hint does not apply."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.configure(
        events=[{"type": "result", "is_error": True, "result": "Invalid API key"}],
        turn_exit=1,
    )
    with pytest.raises(KISSError) as info:
        _run_turn(tmp_path)
    assert "Invalid API key" in str(info.value)
    assert SUBSCRIPTION_HINT not in str(info.value)


def test_hint_follows_the_switch_the_turn_was_launched_with(
    fake_claude: _FakeClaude, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The switch is read once per launch: a settings flip while the CLI
    runs must not change whether the failure carries the hint (the turn
    ran without the API keys, so the hint is what explains the login
    failure)."""
    gate = tmp_path / "gate"
    fake_claude.configure(
        events=[{"type": "result", "is_error": True, "result": _LOGIN_FAILURE}],
        turn_exit=1,
        turn_gate=str(gate),
    )
    errors: list[BaseException] = []
    worker = threading.Thread(target=_run_turn_collecting, args=(tmp_path, errors))
    worker.start()
    deadline = time.monotonic() + 10
    while not fake_claude.record_path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert fake_claude.record_path.exists(), "the fake claude never started"
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", False)
    gate.touch()
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], KISSError)
    assert _LOGIN_FAILURE in str(errors[0])
    assert SUBSCRIPTION_HINT in str(errors[0])


def _flip_the_api_key(_frame_locals: dict[str, Any]) -> bool:
    """A ``Pause`` hook that never pauses: the panel deletes the API key, or saves one."""
    if os.environ.pop("ANTHROPIC_API_KEY", None) is None:
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-saved-mid-launch"
    return False


@pytest.mark.parametrize(
    ("model_name", "change_at"),
    [("cc/claude-opus-5-5", environ_without.__code__), ("cc/opus", _CLIProcess.__init__.__code__)],
)
def test_billing_follows_the_credentials_the_cli_was_launched_with(
    monkeypatch: pytest.MonkeyPatch, model_name: str, change_at: CodeType
) -> None:
    """Switch off, and the panel deletes, then saves, the API key during a launch (as its
    environment is copied, or just before the spawn): only a child given the key is API spend.
    The child is this interpreter, launched as a turn's CLI is, saying whether it holds the key."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-test")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    model = ClaudeCodeModel(model_name, {"timeout": 120})
    child = [sys.executable, "-c", "import os; print(int('ANTHROPIC_API_KEY' in os.environ))"]
    for change in ("deleted", "saved"):
        with Pause(change_at, _flip_the_api_key), model._cli_turn(child, "key probe") as proc:
            has_key = bool(int("".join(proc.lines())))
        assert model._stamp_billing({})["api_billed"] is has_key, f"key {change} mid-launch"


def test_failure_without_a_result_text_keeps_the_exit_error(
    fake_claude: _FakeClaude, tmp_path: Path
) -> None:
    """No ``is_error`` result (a crash): the plain exit error, no hint."""
    fake_claude.configure(events=[_OK_EVENTS[0]], turn_exit=3)
    with pytest.raises(KISSError) as info:
        _run_turn(tmp_path)
    assert "exit 3" in str(info.value)
    assert SUBSCRIPTION_HINT not in str(info.value)


def test_auth_status_reports_the_cli_json_in_the_stripped_env(
    fake_claude: _FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``claude auth status`` runs without the API key and its JSON is returned."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CLAUDE_CODE_OAUTH_TOKEN", _PANEL_TOKEN)
    status = claude_auth_status()
    assert status["installed"] is True
    assert status["loggedIn"] is True
    assert status["authMethod"] == "claude.ai"
    assert status["subscriptionType"] == "max"
    assert status["email"] == "me@example.com"
    assert status["useSubscription"] is True
    assert status["hasToken"] is True
    assert status["sawApiKey"] is False
    assert "error" not in status


def test_auth_status_with_the_switch_off_sees_the_api_key(
    fake_claude: _FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Off, the status check runs in the inherited environment."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", False)
    fake_claude.configure(auth={"loggedIn": True, "authMethod": "api_key"}, auth_exit=0)
    status = claude_auth_status()
    assert status["sawApiKey"] is True
    assert status["authMethod"] == "api_key"
    assert status["useSubscription"] is False
    assert status["hasToken"] is False


def test_auth_status_not_logged_in(fake_claude: _FakeClaude) -> None:
    """Exit 1 with a logged-out JSON is a plain not-logged-in status."""
    fake_claude.configure(auth={"loggedIn": False, "authMethod": None}, auth_exit=1)
    status = claude_auth_status()
    assert status["loggedIn"] is False
    assert status["authMethod"] == "none"
    assert "error" not in status


def test_auth_status_without_json_reports_an_error(fake_claude: _FakeClaude) -> None:
    """An old CLI printing text instead of JSON yields ``error``."""
    fake_claude.configure(auth_raw="error: unknown command 'auth'\n", auth_exit=2)
    status = claude_auth_status()
    assert status["installed"] is True
    assert status["loggedIn"] is False
    assert "exit 2" in status["error"]
    assert "unknown command" in status["error"]


def _save_settings(changed: dict[str, Any], _frame_locals: dict[str, Any]) -> bool:
    """A ``Pause`` hook that never pauses: the panel saves the settings *changed*."""
    for name, value in changed.items():
        setattr(config_module.DEFAULT_CONFIG, name, value)
    return False


# Where a child is started; unwrapped, because the suite's reaper wraps it to track the child.
_POPEN_INIT = inspect.unwrap(subprocess.Popen.__init__).__code__


class _Launches:
    """Profile hook: the ``env`` of each child the profiled thread starts (``None``: its own)."""

    def __init__(self) -> None:
        self.envs: list[dict[str, str] | None] = []

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is _POPEN_INIT:
            self.envs.append(frame.f_locals["env"])


@pytest.mark.parametrize(
    ("switch", "token", "changed"),
    [
        (True, "", {"claude_code_use_subscription": False}),
        (False, "", {"claude_code_use_subscription": True}),
        (True, _PANEL_TOKEN, {"CLAUDE_CODE_OAUTH_TOKEN": ""}),
        (True, "", {"CLAUDE_CODE_OAUTH_TOKEN": _PANEL_TOKEN}),
    ],
    ids=["switched-off", "switched-on", "token-removed", "token-saved"],
)
def test_auth_status_names_the_settings_its_cli_was_asked_under(
    fake_claude: _FakeClaude,
    monkeypatch: pytest.MonkeyPatch,
    switch: bool,
    token: str,
    changed: dict[str, Any],
) -> None:
    """The panel saves another switch or token while the status looks for the CLI: the
    switch and the token it reports are those the CLI was run under, not a mix of the two.
    What it was run under is read where it is started: the environment handed to the child."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", switch)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "CLAUDE_CODE_OAUTH_TOKEN", token)
    launches = _Launches()
    profiler = sys.getprofile()
    sys.setprofile(launches)
    try:
        with Pause(shutil.which.__code__, functools.partial(_save_settings, changed)):
            status = claude_auth_status()
    finally:
        sys.setprofile(profiler)
    assert (status["useSubscription"], status["hasToken"]) == (switch, bool(token))
    (env,) = launches.envs  # the one child: ``claude auth status``
    child = os.environ if env is None else env
    assert ("ANTHROPIC_API_KEY" in child) is not switch
    assert child.get("CLAUDE_CODE_OAUTH_TOKEN", "") == token


def test_auth_status_without_the_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No ``claude`` on PATH: ``installed`` is False with a reason."""
    monkeypatch.setenv("PATH", str(tmp_path))
    status = claude_auth_status()
    assert status["installed"] is False
    assert "not found on PATH" in status["error"]


def test_auth_status_when_the_cli_cannot_run(
    fake_claude: _FakeClaude, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An executable that cannot start (or hangs past the timeout) is an error."""
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "claude").write_text("#!/nonexistent/interpreter\n")
    (broken / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{broken}{os.pathsep}{os.environ['PATH']}")
    status = claude_auth_status()
    assert status["installed"] is True
    assert "failed" in status["error"]


_SAVED_KEY = {"loggedIn": True, "authMethod": "api_key"}
_NO_LOGIN = {"loggedIn": False, "authMethod": "none"}


@pytest.mark.parametrize(
    ("auth", "exported", "switch"),
    [
        (_LOGGED_IN, True, True),
        (_SAVED_KEY, True, False),
        (_SAVED_KEY, False, True),
        (_NO_LOGIN, True, False),
        (_NO_LOGIN, False, None),
    ],
    ids=["subscription", "saved-key", "saved-key-alone", "no-login", "nothing"],
)
def test_a_live_test_bills_what_the_host_can_pay_with(
    fake_claude: _FakeClaude,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    auth: dict[str, Any],
    exported: bool,
    switch: bool | None,
) -> None:
    """``claude_live_billing``, the fixture of the live ``cc/`` tests, sets the switch.

    On where the CLI has a login to a subscription, off where it has
    none and a key is exported, and no test where there is neither.  A
    key the CLI saved at an earlier ``/login`` counts as no login beside
    an exported key: ``claude auth status`` reports such a key whether
    or not a turn can still use it, and the live tests of a machine in
    that state failed with "Not logged in" (2026-12-10 to 2026-12-22).
    """
    fake_claude.configure(auth=auth)
    if not exported:
        monkeypatch.delenv("ANTHROPIC_API_KEY")
    if switch is None:
        with pytest.raises(pytest.skip.Exception, match="not logged in"):
            request.getfixturevalue("claude_live_billing")
        return
    request.getfixturevalue("claude_live_billing")
    assert config_module.DEFAULT_CONFIG.claude_code_use_subscription is switch


def test_apply_config_to_env_mirrors_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stored switch reaches ``DEFAULT_CONFIG``; a missing key means the default."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", True)
    apply_config_to_env({"max_budget": 1.0, "claude_code_use_subscription": False})
    assert config_module.DEFAULT_CONFIG.claude_code_use_subscription is False
    apply_config_to_env({"max_budget": 1.0})
    assert config_module.DEFAULT_CONFIG.claude_code_use_subscription is DEFAULTS[
        "claude_code_use_subscription"
    ]
    assert DEFAULTS["claude_code_use_subscription"] is True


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

    def wait_for(self, event_type: str, timeout: float = 20.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.printer.lock:
                for msg in self.printer.messages:
                    if msg.get("type") == event_type:
                        return dict(msg)
            time.sleep(0.02)
        raise AssertionError(f"no {event_type} event within {timeout}s")


def test_get_claude_code_status_command_answers_the_sender(
    fake_claude: _FakeClaude,
) -> None:
    """``getClaudeCodeStatus`` replies ``claudeCodeStatus`` stamped with the connId."""
    assert "getClaudeCodeStatus" in _CommandsMixin._HANDLERS
    server = _FakeServer()
    server._cmd_get_claude_code_status({"connId": "c7"})
    msg = server.wait_for("claudeCodeStatus")
    assert msg["connId"] == "c7"
    assert msg["loggedIn"] is True
    assert msg["authMethod"] == "claude.ai"
    assert msg["useSubscription"] is True
    assert msg["sawApiKey"] is False

    server = _FakeServer()
    server._cmd_get_claude_code_status({})
    msg = server.wait_for("claudeCodeStatus")
    assert "connId" not in msg
