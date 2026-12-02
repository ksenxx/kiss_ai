# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The model picker lists a ``cc/`` or ``codex/`` model at what a turn on it is billed at.

The catalog prices the Claude Code and Codex CLI models at zero: by
default a turn bills the user's subscription.  With the subscription
switch off and an API key in the CLI's environment the adapters bill
every turn at the API price of the model named after the prefix, yet
``AgentServer._offered_models`` sent the catalog's zero whatever the
switches said, so the picker read ``$0.00 / $0.00`` for a model whose
turn of 100,000 tokens in and out cost $2.40 (``cc/claude-opus-5-5``) or
$6.00 (``codex/gpt-6-astra``); found by the 2026-12-02 cost audit.

Each test asks the real ``AgentServer`` for its ``models`` reply and
runs real agent turns against stand-in ``claude`` / ``codex``
executables on PATH that print a scripted turn, so a row's prices are
compared with the bill of a turn launched in the same configuration.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kiss.core import config as config_module
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models.codex_model import API_KEY_LOGIN_ERROR
from kiss.core.models.model_info import calculate_cost, get_model_prices, is_known_model
from kiss.tests.conftest import install_cli_script, posix_only

pytestmark = posix_only("the fake CLIs are POSIX scripts")

# Every variable that says who pays for a CLI turn.
_CREDENTIALS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "OPENAI_API_KEY",
    "CODEX_API_KEY",
    "CODEX_ACCESS_TOKEN",
)
_KEYS = {"ANTHROPIC_API_KEY": "sk-ant-api-test", "OPENAI_API_KEY": "sk-openai-test"}
_CLI_PREFIXES = ("cc/", "codex/")
# The audit's two examples.
_CC_OPUS, _CODEX_ASTRA = "cc/claude-opus-5-5", "codex/gpt-6-astra"
_FREE = (0.0, 0.0)
_API_PRICE = "API price"

# The model the fake ``codex app-server`` names as the CLI's default.
_CODEX_DEFAULT = "gpt-6.1-sol"

# A stand-in for both CLIs.  Run as ``codex app-server`` (how the adapter
# learns which model ``codex/default`` runs) it answers the JSON-RPC
# lines on stdin; run any other way it is a turn: it reads the prompt on
# stdin and prints the events of its JSON file, one per line.
_FAKE_CLI = """#!/usr/bin/env python3
import json, pathlib, sys
if sys.argv[1:2] == ["app-server"]:
    for line in sys.stdin:
        rpc_id = json.loads(line).get("id")
        models = [{{"id": {default!r}, "isDefault": True}}]
        if rpc_id is not None:
            print(json.dumps({{"id": rpc_id, "result": {{"data": models}}}}), flush=True)
    sys.exit(0)
sys.stdin.read()
for event in json.loads(pathlib.Path({events_path!r}).read_text()):
    print(json.dumps(event), flush=True)
"""

# A daemon whose Anthropic SDK (argv[1] holds a stand-in that raises on
# import) does not load: it prints two rows of its model list.  It exits
# without waiting for the daemon's prewarm thread, which is mid-import.
_LIST_WITH_BROKEN_SDK = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
from kiss.server.server import AgentServer
rows = {row["name"]: row for row in AgentServer()._offered_models()}
print(json.dumps([rows[name] for name in sys.argv[2:]]), flush=True)
os._exit(0)
"""

# The usage of every scripted turn: more output than input, so a row
# whose two prices were swapped would not add up to the bill.
_TOKENS_IN, _TOKENS_OUT = 1000, 2000

_CODEX_TURN = [
    {"type": "thread.started", "thread_id": "t-1"},
    {"type": "item.completed", "item": {"type": "agent_message", "text": "word"}},
    {
        "type": "turn.completed",
        "usage": {
            "input_tokens": _TOKENS_IN,
            "cached_input_tokens": 0,
            "output_tokens": _TOKENS_OUT,
        },
    },
]


def _claude_turn(model: str = "") -> list[dict[str, Any]]:
    """A complete ``stream-json`` turn; its init event names *model* when given."""
    events: list[dict[str, Any]] = []
    if model:
        events.append({"type": "system", "subtype": "init", "model": model})
    events.append({"type": "assistant", "message": {"content": [{"type": "text", "text": "word"}]}})
    usage = {"input_tokens": _TOKENS_IN, "output_tokens": _TOKENS_OUT}
    events.append({"type": "result", "result": "word", "usage": usage})
    return events


@pytest.fixture
def claude_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fake ``claude`` and ``codex`` on PATH, no credential anywhere, both switches on.

    Returns:
        The file the fake ``claude`` reads its turn from; it starts
        with a turn that names no model.
    """
    for name in _CREDENTIALS:
        # Set, then deleted: the undo of the first puts back what the
        # variable held before the test, also after a settings save of
        # the test wrote it (``save_api_key`` sets ``os.environ`` itself).
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.delenv("KISS_MODEL", raising=False)
    monkeypatch.setenv("KISS_WORKDIR", str(tmp_path))
    # ``save_api_key`` scrubs the shell RC files of the home.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    events = {name: tmp_path / f"{name}-events.json" for name in ("claude", "codex")}
    for name, path in events.items():
        source = _FAKE_CLI.format(default=_CODEX_DEFAULT, events_path=str(path))
        install_cli_script(bin_dir / name, source)
    events["claude"].write_text(json.dumps(_claude_turn()))
    events["codex"].write_text(json.dumps(_CODEX_TURN))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    _configure(monkeypatch, subscription=True)
    return events["claude"]


def _configure(monkeypatch: pytest.MonkeyPatch, subscription: bool, **credentials: str) -> None:
    """Put *credentials* in the environment and set both subscription switches.

    The state a settings save leaves a daemon in: the keys in its
    environment and in ``DEFAULT_CONFIG``, the switches in ``DEFAULT_CONFIG``.
    """
    for name, value in credentials.items():
        monkeypatch.setenv(name, value)
    config = config_module.Config()  # reads the keys from the environment
    config.claude_code_use_subscription = subscription
    config.codex_use_subscription = subscription
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG", config)


class _Page:
    """One page of the real ``AgentServer``: the commands it sends, the events it is sent."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import kiss.server.server as server_module

        self.server = server_module.AgentServer()
        self.events: list[dict[str, Any]] = []
        monkeypatch.setattr(self.server.printer, "broadcast", self.events.append)

    def rows_after(self, command: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Send *command*; return the rows of the ``models`` reply it brings, by model name."""
        del self.events[:]
        self.server._handle_command({**command, "connId": "page-1"})
        (reply,) = [event for event in self.events if event.get("type") == "models"]
        assert reply["connId"] == "page-1"
        rows = {row["name"]: row for row in reply["models"]}
        assert len(rows) == len(reply["models"]), "a model is listed twice"
        return rows


def _picker_rows(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """The rows a page's ``getModels`` is answered with, by model name."""
    return _Page(monkeypatch).rows_after({"type": "getModels"})


def _prices(row: dict[str, Any]) -> tuple[float, float]:
    """The per-1M prices the picker prints for *row*, which must carry no label instead."""
    assert "cost_label" not in row, row
    return row["inp"], row["out"]


def _prices_after_save(
    page: _Page, config: dict[str, Any], keys: dict[str, str]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Save *config* and the API *keys* as the Settings sheet does.

    Returns:
        The prices of :data:`_CC_OPUS` and of :data:`_CODEX_ASTRA` in the
        list the save is answered with.
    """
    # The Chrome bridge box unticked: a save must not start the bridge here.
    config = {"chrome_bridge": False, **config}
    rows = page.rows_after({"type": "saveConfig", "config": config, "apiKeys": keys})
    return _prices(rows[_CC_OPUS]), _prices(rows[_CODEX_ASTRA])


def _turn_cost(model_name: str, tmp_path: Path) -> float:
    """What one real agent turn on *model_name* is billed, for the scripted usage."""
    agent = KISSAgent("picker price")
    agent.run(
        model_name=model_name,
        prompt_template="Say the word.",
        is_agentic=False,
        verbose=False,
        model_config={"work_dir": str(tmp_path), "timeout": 30},
    )
    assert agent.total_tokens_used == _TOKENS_IN + _TOKENS_OUT
    return agent.budget_used


def _cost_at(prices: tuple[float, float]) -> float:
    """What the scripted usage costs at the per-1M *prices* of a row."""
    return (_TOKENS_IN * prices[0] + _TOKENS_OUT * prices[1]) / 1_000_000


def test_api_billed_cli_models_are_listed_at_the_price_of_their_turns(
    claude_events: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switches off, keys inherited: a row shows the API model's prices, and a turn costs that."""
    _configure(monkeypatch, subscription=False, **_KEYS)

    rows = _picker_rows(monkeypatch)

    # The audit's two examples, an effort alias and the direct model's own row.
    opus = _prices(rows["cc/claude-opus-5-5"])
    assert opus == get_model_prices("claude-opus-5-5") != _FREE
    assert opus == _prices(rows["claude-opus-5-5"])
    assert _prices(rows["cc/claude-opus-5-5-high"]) == opus
    astra = _prices(rows["codex/gpt-6-astra"])
    assert astra == get_model_prices("gpt-6-astra") != _FREE
    assert _turn_cost("cc/claude-opus-5-5", tmp_path) == pytest.approx(
        calculate_cost("claude-opus-5-5", _TOKENS_IN, _TOKENS_OUT)
    )

    # Every CLI model the picker lists: its turn is billed what its row says.
    cli_rows = {name: row for name, row in rows.items() if name.startswith(_CLI_PREFIXES)}
    assert {name.partition("/")[0] for name in cli_rows} == {"cc", "codex"}
    for name, row in cli_rows.items():
        if "cost_label" in row:
            # Only a name that is no API model of the catalog goes unpriced.
            assert not is_known_model(name.partition("/")[2]), name
            continue
        prices = _prices(row)
        assert prices[0] > 0 and prices[1] > 0, name
        assert _turn_cost(name, tmp_path) == pytest.approx(_cost_at(prices)), name


def test_api_billed_cli_model_of_no_known_api_model_is_labelled_not_priced(
    claude_events: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cc/opus`` and ``codex/default`` name what only the CLI resolves: no price, never $0."""
    _configure(monkeypatch, subscription=False, **_KEYS)

    rows = _picker_rows(monkeypatch)

    for name in ("cc/opus", "cc/sonnet", "cc/haiku", "codex/default"):
        assert rows[name]["cost_label"] == _API_PRICE, name
        # The numbers stay, as on a router's row, for a page that prints no label.
        assert (rows[name]["inp"], rows[name]["out"]) == (0, 0), name
    # The turns are not free: the CLI resolves the alias, the API bills that model.
    claude_events.write_text(json.dumps(_claude_turn("claude-opus-5-5")))
    opus = _cost_at(_prices(rows["claude-opus-5-5"]))
    assert _turn_cost("cc/opus", tmp_path) == pytest.approx(opus) != 0
    default = calculate_cost(_CODEX_DEFAULT, _TOKENS_IN, _TOKENS_OUT)
    assert _turn_cost("codex/default", tmp_path) == pytest.approx(default) != 0


def test_subscription_billed_cli_models_stay_free(
    claude_events: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch on, or off with no key to inherit: the plan pays and the rows say so."""
    for subscription, credentials in ((False, {}), (True, _KEYS)):
        _configure(monkeypatch, subscription=subscription, **credentials)

        rows = _picker_rows(monkeypatch)

        cli_rows = {name: row for name, row in rows.items() if name.startswith(_CLI_PREFIXES)}
        assert {name.partition("/")[0] for name in cli_rows} == {"cc", "codex"}
        for name, row in cli_rows.items():
            assert _prices(row) == _FREE, name
        for name in ("cc/claude-opus-5-5", "cc/opus", "codex/gpt-6-astra", "codex/default"):
            assert _turn_cost(name, tmp_path) == 0.0, name


def test_a_cli_that_is_not_installed_has_no_rows_and_the_other_is_priced(
    claude_events: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One CLI on PATH: its models are listed at the API prices, the missing CLI's not at all."""
    _configure(monkeypatch, subscription=False, **_KEYS)
    page = _Page(monkeypatch)
    bin_dir = tmp_path / "bin"
    monkeypatch.setenv("PATH", str(bin_dir))

    (bin_dir / "claude").rename(tmp_path / "claude")
    rows = page.rows_after({"type": "getModels"})
    assert not [name for name in rows if name.startswith("cc/")]
    assert _prices(rows[_CODEX_ASTRA]) == get_model_prices("gpt-6-astra") != _FREE

    # The other way round.  (A Codex app installed outside PATH would still list ``codex/``.)
    (tmp_path / "claude").rename(bin_dir / "claude")
    (bin_dir / "codex").unlink()
    rows = page.rows_after({"type": "getModels"})
    assert _prices(rows[_CC_OPUS]) == get_model_prices("claude-opus-5-5") != _FREE


def test_models_are_listed_when_the_claude_adapter_does_not_import(
    claude_events: Path, tmp_path: Path
) -> None:
    """Keys pay but the Anthropic SDK is broken: the list still comes, ``cc/`` rows as cataloged."""
    sdk = tmp_path / "broken-sdk" / "anthropic"
    sdk.mkdir(parents=True)
    (sdk / "__init__.py").write_text("raise ImportError('stand-in for an SDK that does not load')")
    env = {
        **os.environ,
        **_KEYS,
        "KISS_HOME": str(tmp_path / "kiss-home"),
        "KISS_CLAUDE_CODE_USE_SUBSCRIPTION": "0",
        "KISS_CODEX_USE_SUBSCRIPTION": "0",
    }

    listed = subprocess.run(
        [sys.executable, "-c", _LIST_WITH_BROKEN_SDK, str(sdk.parent), _CC_OPUS, _CODEX_ASTRA],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert listed.returncode == 0, listed.stderr[-2000:]
    cc_row, codex_row = json.loads(listed.stdout.splitlines()[-1])
    # No ``cc/`` turn can start without its adapter; the Codex one is untouched.
    assert _prices(cc_row) == _FREE
    assert _prices(codex_row) == get_model_prices("gpt-6-astra") != _FREE


def test_each_cli_family_follows_its_own_switch_and_credential(
    claude_events: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bearer token bills ``cc/`` turns as a key does; Codex with its switch on stays free."""
    credentials = {"ANTHROPIC_AUTH_TOKEN": "bearer-test", "OPENAI_API_KEY": _KEYS["OPENAI_API_KEY"]}
    _configure(monkeypatch, subscription=True, **credentials)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", False)

    rows = _picker_rows(monkeypatch)

    sonnet = _prices(rows["cc/claude-sonnet-5-5"])
    assert sonnet == get_model_prices("claude-sonnet-5-5") != _FREE
    assert _turn_cost("cc/claude-sonnet-5-5", tmp_path) == pytest.approx(_cost_at(sonnet))
    assert _prices(rows["codex/gpt-6-astra"]) == _FREE
    assert _turn_cost("codex/gpt-6-astra", tmp_path) == 0.0


def test_codex_api_key_login_decides_the_price_as_it_decides_the_bill(
    claude_events: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``codex login --with-api-key`` login is billed unless an access token outranks it."""
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "auth.json").write_text(json.dumps({"auth_mode": "apikey"}))
    _configure(monkeypatch, subscription=False)

    astra = _prices(_picker_rows(monkeypatch)["codex/gpt-6-astra"])
    assert astra == get_model_prices("gpt-6-astra") != _FREE
    assert _turn_cost("codex/gpt-6-astra", tmp_path) == pytest.approx(_cost_at(astra))

    # The CLI reads an access token before the saved login: the plan pays.
    _configure(monkeypatch, subscription=False, CODEX_ACCESS_TOKEN="codex-token")
    assert _prices(_picker_rows(monkeypatch)["codex/gpt-6-astra"]) == _FREE
    assert _turn_cost("codex/gpt-6-astra", tmp_path) == 0.0

    # Switch on: a turn the saved key would pay for is refused, so nothing is billed.
    monkeypatch.delenv("CODEX_ACCESS_TOKEN")
    _configure(monkeypatch, subscription=True)
    assert _prices(_picker_rows(monkeypatch)["codex/gpt-6-astra"]) == _FREE
    with pytest.raises(KISSError, match="logged in with an API key") as refused:
        _turn_cost("codex/gpt-6-astra", tmp_path)
    assert API_KEY_LOGIN_ERROR in str(refused.value)


def test_a_settings_save_answers_with_the_list_at_its_new_prices(
    claude_events: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A switch flipped or a key saved or deleted in Settings reprices the picker at once."""
    page = _Page(monkeypatch)
    api_prices = (get_model_prices("claude-opus-5-5"), get_model_prices("gpt-6-astra"))

    assert _prices_after_save(page, {}, {}) == (_FREE, _FREE)
    # Both switches off, no key yet: the logins still pay.
    off = {"claude_code_use_subscription": False, "codex_use_subscription": False}
    assert _prices_after_save(page, off, {}) == (_FREE, _FREE)
    assert _prices_after_save(page, {}, _KEYS) == api_prices
    assert _turn_cost(_CC_OPUS, tmp_path) == pytest.approx(_cost_at(api_prices[0]))
    assert _turn_cost(_CODEX_ASTRA, tmp_path) == pytest.approx(_cost_at(api_prices[1]))
    # One key deleted: that family is the plan's again.
    assert _prices_after_save(page, {}, {"ANTHROPIC_API_KEY": ""}) == (_FREE, api_prices[1])
    anthropic_key = {"ANTHROPIC_API_KEY": _KEYS["ANTHROPIC_API_KEY"]}
    assert _prices_after_save(page, {}, anthropic_key) == api_prices
    # One switch back on, the keys still stored.
    assert _prices_after_save(page, {"codex_use_subscription": True}, {}) == (api_prices[0], _FREE)
    assert _prices_after_save(page, {"claude_code_use_subscription": True}, {}) == (_FREE, _FREE)
    assert _turn_cost(_CC_OPUS, tmp_path) == 0.0
    assert _turn_cost(_CODEX_ASTRA, tmp_path) == 0.0


# A daemon that lists its models while the billing of one CLI cannot be
# read.  argv[1] names that CLI's adapter module and argv[2] how it fails
# ("missing": it does not import; "failing": it is the real module but
# for its billing readings, which raise); the rest are the rows to print.
_LIST_WITH_AN_UNREADABLE_CLI = """
import importlib, json, os, sys, types
from kiss.server.server import AgentServer
server = AgentServer()
module, how = sys.argv[1], sys.argv[2]
stand_in = None
if how == "failing":
    def fail(*args):
        raise RuntimeError("stand-in for a billing reading that fails")
    real = importlib.import_module(module)
    stand_in = types.ModuleType(module)
    stand_in.__dict__.update(real.__dict__)
    for name in ("claude_api_billed", "claude_api_model", "codex_api_billed", "codex_api_model"):
        if hasattr(real, name):
            setattr(stand_in, name, fail)
sys.modules[module] = stand_in
rows = {row["name"]: row for row in server._offered_models()}
print(json.dumps([rows[name] for name in sys.argv[3:]]), flush=True)
os._exit(0)
"""


@pytest.mark.parametrize(
    ("adapter", "how", "unread", "read", "read_as"),
    [
        ("kiss.core.models.codex_model", "failing", _CODEX_ASTRA, _CC_OPUS, "claude-opus-5-5"),
        ("kiss.core.models.claude_code_model", "failing", _CC_OPUS, _CODEX_ASTRA, "gpt-6-astra"),
        ("kiss.core.models.claude_code_model", "missing", _CC_OPUS, _CODEX_ASTRA, "gpt-6-astra"),
    ],
)
def test_models_are_listed_when_the_billing_of_one_cli_cannot_be_read(
    claude_events: Path,
    tmp_path: Path,
    adapter: str,
    how: str,
    unread: str,
    read: str,
    read_as: str,
) -> None:
    """Keys pay but one CLI's billing cannot be read: the list still comes.

    A row's price is a label; the list is what a page picks its model
    from.  Whatever stops the reading of one CLI (a reading raises, or
    the Claude adapter does not import), its rows stay as cataloged and
    the other CLI's rows are priced as its turns are.  The Codex adapter
    has no "missing" case: listing the catalog's models needs it to find
    the ``codex`` executable, whatever the picker does.
    """
    env = {
        **os.environ,
        **_KEYS,
        "KISS_HOME": str(tmp_path / "kiss-home"),
        "KISS_CLAUDE_CODE_USE_SUBSCRIPTION": "0",
        "KISS_CODEX_USE_SUBSCRIPTION": "0",
    }

    listed = subprocess.run(
        [sys.executable, "-c", _LIST_WITH_AN_UNREADABLE_CLI, adapter, how, unread, read],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert listed.returncode == 0, listed.stderr[-2000:]
    unread_row, read_row = json.loads(listed.stdout.splitlines()[-1])
    assert _prices(unread_row) == _FREE
    assert _prices(read_row) == get_model_prices(read_as) != _FREE
