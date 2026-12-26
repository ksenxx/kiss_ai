# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the accounts every connector can hold.

A run's ``workspace`` option names an account of the connector it runs:
the account's files are in ``<connector>/accounts/<name>/`` and its vault
entry is ``<root>-<name>``, while the account ``default`` stays where a
connector's files and vault entry have always been.  The tests drive the
real agents against the suite's local servers and the real Muse daemon.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import functools
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import requests

from kiss.agents.sorcar.channel_workspace import (
    WORKSPACE_ENV_VAR,
    current_workspace,
    enter_workspace,
    exit_workspace,
    held_workspace,
    run_in_workspace,
    use_workspace,
    use_workspace_in_process,
)
from kiss.agents.third_party_agents import (
    _google_oauth,
    _kiss_web_launcher,
    auth_status,
    channel_accounts,
)
from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelRunner,
    _load_gateway_state,
    channel_override_config,
    channel_state_lock,
    default_channel_state,
    derive_state_path,
    load_channel_state,
    save_channel_state,
    state_changes,
)
from kiss.agents.third_party_agents._device_auth import ConsentSession, LoopbackPkceSession
from kiss.agents.third_party_agents.discord import discord_sea
from kiss.agents.third_party_agents.gmail.gmail_sea import GmailAgent
from kiss.agents.third_party_agents.line.line_sea import LineChannelBackend
from kiss.agents.third_party_agents.line.line_sea import _config as line_config
from kiss.agents.third_party_agents.muse_auth._common import (
    SERVICE_HOSTS,
    TOKEN_ENDPOINT_HOSTS,
    builtin_hosts,
    muse_auth_dir,
    policy_service,
    request_action,
    scratch_root,
    service_root,
    valid_token_endpoint,
)
from kiss.agents.third_party_agents.muse_auth.client import (
    clear_credentials,
    enrolled_services,
    grant,
    store_credentials,
)
from kiss.agents.third_party_agents.recent_messages import _channel_sections
from kiss.agents.third_party_agents.slack import slack_sea
from kiss.agents.third_party_agents.telegram import telegram_sea
from kiss.agents.third_party_agents.telegram.telegram_sea import TelegramAgent
from kiss.core import singularity, user_context
from kiss.core.file_lock import lock_exclusive
from kiss.core.user_context import UserContext
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.agents.third_party_agents.channel_agent_registry import (
    ALL_CHANNEL_AGENTS,
    get_agent_class,
)
from kiss.tests.agents.third_party_agents.channel_backends import RecordingBackend
from kiss.tests.agents.third_party_agents.google_test_utils import (
    CLIENT_ID,
    CLIENT_SECRET,
    GoogleServer,
    approve,
    finish,
    read_json,
    sign_in,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import loopback_policy, tools_by_name
from kiss.tests.agents.third_party_agents.recording_daemon import serve_recording_daemon
from kiss.tests.agents.third_party_agents.recording_http import RecordingHandler, recording_server
from kiss.tests.agents.third_party_agents.telegram_bot_api import BotApiServer, serve_bot_api
from kiss.tests.agents.third_party_agents.test_mattermost_recent_messages import (  # noqa: F401
    _SINCE,
    _Mattermost,
    mattermost,
)
from kiss.tests.agents.third_party_agents.test_mattermost_recent_messages import (
    _signed_in as _mattermost_signed_in,
)
from kiss.tests.conftest import posix_only, source_pinned_env
from kiss.tests.server.pause import Pause, Pauses, any_call, noted_on

_NOT_A_NAME = 'is not an account name: use lowercase letters, digits and "_", at most 32 characters'
# The code a removal of a folder runs (the type stubs declare ``rmtree`` as a protocol).
_RMTREE = shutil.rmtree.__code__  # type: ignore[attr-defined]
# The code a thread runs as it asks for the lock of ``state_changes``.
_STATE_CHANGES = state_changes.__wrapped__.__code__  # type: ignore[attr-defined]


def test_account_names_folders_and_services(tmp_path: Path) -> None:
    for name in ("default", "work", "a", "0", "team_2", "a" * 32):
        assert channel_accounts.checked(name) == name
    refused = ("", "My Team", "Work", "a-b", "_a", "a" * 33, "..", "a/b", "a.b", "wörk", "work\n")
    for name in refused:
        with pytest.raises(ValueError) as refusal:
            channel_accounts.checked(name)
        assert str(refusal.value) == f"{name!r} {_NOT_A_NAME}"

    channel_dir = tmp_path / "telegram"
    assert channel_accounts.path(channel_dir) == channel_dir
    assert channel_accounts.path(channel_dir, "webhook", "x") == channel_dir / "webhook" / "x"
    assert channel_accounts.service("telegram") == "telegram"
    assert channel_accounts.service("telegram", "work") == "telegram-work"
    with use_workspace("work"):
        work_dir = channel_dir / "accounts" / "work"
        assert channel_accounts.path(channel_dir) == work_dir
        assert channel_accounts.path(channel_dir, "", "x.json") == work_dir / "x.json"
        assert channel_accounts.service("telegram") == "telegram-work"
        assert channel_accounts.service("telegram", "default") == "telegram"
        # Mapping twice changes nothing, and a name that is already an
        # account's, a scratch enrollment's or a Slack workspace's is kept.
        for kept in ("telegram-work", "telegram-pending-0123456789abcdef", "slack-my_team-1a2b3c"):
            assert channel_accounts.service(kept) == kept
    # A name no path or service can be built from is refused where it is used.
    with use_workspace("../../etc"):
        with pytest.raises(ValueError, match="is not an account name"):
            channel_accounts.path(channel_dir)
        with pytest.raises(ValueError, match="is not an account name"):
            channel_accounts.service("telegram")
        assert channel_accounts.service("slack-my_team-1a2b3c") == "slack-my_team-1a2b3c"

    # The named accounts: a folder or a vault entry, never "default", a
    # scratch enrollment, another connector's entry or a foreign name.
    assert channel_accounts.named(channel_dir, "telegram") == []
    for name in ("work", "default", "Not A Name"):
        (channel_dir / "accounts" / name).mkdir(parents=True)
    (channel_dir / "accounts" / "file").write_text("")
    vault = muse_auth_dir() / "vault"
    vault.mkdir(parents=True)
    for entry in ("telegram", "telegram-team2", "telegram-pending-0123456789abcdef", "telegramx-b"):
        (vault / f"{entry}.json").write_text("{}")
    assert channel_accounts.named(channel_dir, "telegram") == ["team2", "work"]
    assert channel_accounts.named(channel_dir, "") == ["work"]

    # A guest's accounts are in the guest's own store, and no name leads out of it.
    store = tmp_path / "guest_store"
    guest = UserContext("guest@example.com", store, tmp_path / "guest_home")
    with user_context.use(guest), use_workspace("work"):
        in_store = store / "third_party_agents" / "telegram" / "accounts" / "work" / "config.json"
        assert telegram_sea._config.path == in_store
    with user_context.use(guest), use_workspace("../../../../owner"):
        with pytest.raises(ValueError, match="is not an account name"):
            telegram_sea._config.load()


@posix_only("creating a symlink needs no privilege")
def test_no_link_leads_to_a_file_of_an_account(tmp_path: Path) -> None:
    channel_dir = tmp_path / "telegram"
    work_dir = channel_dir / "accounts" / "work"
    work_dir.mkdir(parents=True)
    # A link is no account's folder, wherever it leads: the folder of another
    # account, a place outside the connector's, or a whole ``accounts`` elsewhere.
    linked_dir = tmp_path / "linked"
    linked_dir.mkdir()
    links = {
        channel_dir / "accounts" / "alias": work_dir,
        channel_dir / "accounts" / "outside": tmp_path,
        linked_dir / "accounts": channel_dir / "accounts",
    }
    for link, target in links.items():
        link.symlink_to(target, target_is_directory=True)
    vault = muse_auth_dir() / "vault"
    vault.mkdir(parents=True)
    (vault / "telegram-alias.json").write_text("{}")
    assert channel_accounts.named(channel_dir, "telegram") == ["work"]
    assert channel_accounts.named(linked_dir, "") == []
    refused_links = [
        (channel_dir, "alias", (), channel_dir / "accounts" / "alias"),
        (channel_dir, "outside", ("config.json",), channel_dir / "accounts" / "outside"),
        (linked_dir, "work", (), linked_dir / "accounts"),
    ]
    # Nor is a link below the account's folder a place of the account's: a sub-folder
    # that leads to another account's, or the file itself.
    (work_dir / "webhook").symlink_to(channel_dir, target_is_directory=True)
    (work_dir / "config.json").symlink_to(channel_dir / "config.json")
    refused_links += [
        (channel_dir, "work", ("webhook", "config.json"), work_dir / "webhook"),
        (channel_dir, "work", ("config.json",), work_dir / "config.json"),
    ]
    for connector, name, parts, link in refused_links:
        with use_workspace(name), pytest.raises(ValueError) as refusal:
            channel_accounts.path(connector, *parts)
        assert str(refusal.value) == f"the account {name!r} cannot be used: {link} is a link"
    with use_workspace("work"):  # what no link is on the way to is still the account's
        assert channel_accounts.path(channel_dir, "cli") == work_dir / "cli"

    # A connector's second config is in a sub-folder of the account's (Discord's webhook):
    # a link there is refused by the read and by the disconnect, which take nothing of the
    # account the link leads to.
    discord_sea._webhook_config.save({"url": "https://discord.example/default"})
    with use_workspace("work"):
        discord_sea._config.save({"bot_token": "x"})
        link = discord_sea._config.path.parent / "webhook"
    link.symlink_to(discord_sea._webhook_config.path.parent, target_is_directory=True)
    refusal_text = f"the account 'work' cannot be used: {link} is a link"
    with use_workspace("work"), pytest.raises(ValueError) as refusal:
        discord_sea._webhook_config.load()
    assert str(refusal.value) == refusal_text
    assert auth_status.disconnect_channel("discord", "work") == f"ValueError: {refusal_text}"
    assert discord_sea._webhook_config.load() == {"url": "https://discord.example/default"}
    with use_workspace("work"):  # nor was anything of the account itself cleared before that
        assert discord_sea._config.load() == {"bot_token": "x"}

    # The lock file beside a file of the account is the account's as well: with a link in
    # its place nothing is locked, written or created where the link leads.
    with use_workspace("work"):
        telegram_sea._config.save({"bot_token": "x"})
        state = derive_state_path(TelegramAgent, "Telegram", "work", "room")
        config_lock = telegram_sea._config.path.with_name("config.json.lock")
    config_lock.unlink()
    for lock in (config_lock, state.with_suffix(".lock")):
        lock.symlink_to(tmp_path / "elsewhere.lock")
    with use_workspace("work"):
        with pytest.raises(ValueError) as refusal:
            telegram_sea._config.save({"bot_token": "y"})
        assert str(refusal.value) == f"the account 'work' cannot be used: {config_lock} is a link"
        with pytest.raises(ValueError) as refusal, channel_state_lock(state, blocking=False):
            pass
        assert str(refusal.value) == (
            f"the account 'work' cannot be used: {state.with_suffix('.lock')} is a link"
        )
        assert telegram_sea._config.load() == {"bot_token": "x"}
        late = derive_state_path(TelegramAgent, "Telegram", "work", "hall")
    # Nor is a link followed that is put there between the look at the lock file and its opening.
    refusals: list[str] = []
    opener = threading.Thread(target=_refusal_in, args=(refusals, "work", _lock_state, late))
    with Pause(Path.mkdir.__code__, functools.partial(_is_local, "self", late.parent)) as pause:
        opener.start()
        assert pause.paused.wait(30)
        late.with_suffix(".lock").symlink_to(tmp_path / "elsewhere.lock")
    opener.join(30)
    assert refusals == [
        f"the account 'work' cannot be used: {late.with_suffix('.lock')} is a link"
    ]
    # The disconnect looks at the lock file of every config before it clears the first.
    link.unlink()
    with use_workspace("work"):
        webhook_lock = discord_sea._webhook_config.path.with_name("config.json.lock")
    webhook_lock.parent.mkdir()
    webhook_lock.symlink_to(tmp_path / "elsewhere.lock")
    refusal_text = f"the account 'work' cannot be used: {webhook_lock} is a link"
    assert auth_status.disconnect_channel("discord", "work") == f"ValueError: {refusal_text}"
    with use_workspace("work"):
        assert discord_sea._config.load() == {"bot_token": "x"}
    assert not (tmp_path / "elsewhere.lock").exists()
    # The account ``default`` keeps the links its user made, the one of a lock file too.
    kept_lock = telegram_sea._config.path.with_name("config.json.lock")
    kept_lock.symlink_to(tmp_path / "kept.lock")
    telegram_sea._config.save({"bot_token": "d"})
    assert (tmp_path / "kept.lock").exists() and kept_lock.is_symlink()


def _lock_state(state: Path) -> None:
    """Take the lock of the gateway state file *state* and let it go."""
    with channel_state_lock(state, blocking=False):
        pass


def _refusal_in(
    refusals: list[str], account: str, call: Callable[..., object], *args: Any
) -> None:
    """Append what refuses ``call(*args)`` under the binding of *account*: a thread's target."""
    with use_workspace(account), pytest.raises(ValueError) as refusal:
        call(*args)
    refusals.append(str(refusal.value))


def _note_workspace(seen: list[str]) -> None:
    """Append the account the calling thread works on to *seen*."""
    seen.append(current_workspace())


def _in_new_thread(fn: Callable[..., object], *args: Any) -> None:
    """Run ``fn(*args)`` on a new thread that starts in an empty context, and wait for it.

    The context is given: whether a plain thread inherits its starter's
    is an option of the interpreter (``-X thread_inherit_context``).
    """
    thread = threading.Thread(target=fn, args=args, context=contextvars.Context())
    thread.start()
    _join(thread)


def _join(*threads: threading.Thread) -> None:
    """Wait up to 30 seconds for each of *threads* that was started; fail if one still runs."""
    for thread in threads:
        if thread.ident is not None:
            thread.join(30)
    assert not any(thread.is_alive() for thread in threads)


def test_binding_block_nesting_process_and_threads() -> None:
    seen: list[str] = []
    assert current_workspace() == "default"
    with use_workspace("work"):
        assert current_workspace() == "work"
        with use_workspace(""):  # binds nothing
            assert current_workspace() == "work"
        with use_workspace("default"):
            assert current_workspace() == "default"
        with pytest.raises(RuntimeError), use_workspace("other"):
            assert current_workspace() == "other"
            raise RuntimeError("the block failed")
        assert current_workspace() == "work"
        # A copy of the context carries the binding; a thread in an empty
        # context does not, and one that was given the account works on it.
        assert contextvars.copy_context().run(current_workspace) == "work"
        _in_new_thread(_note_workspace, seen)
        _in_new_thread(run_in_workspace, current_workspace(), _note_workspace, seen)
        assert seen == ["default", "work"]
    assert current_workspace() == "default"

    # The account of a channel CLI process: every thread that is in no block.
    use_workspace_in_process("cli")
    try:
        assert current_workspace() == "cli"
        _in_new_thread(_note_workspace, seen)
        assert seen[2:] == ["cli"]
        with use_workspace("work"):
            assert current_workspace() == "work"
    finally:
        use_workspace_in_process("")
    assert current_workspace() == "default"

    # The exported workspace of a channel run is not the binding: code
    # that is no channel tool keeps working on the default account.
    assert enter_workspace("exported") is True
    try:
        assert os.environ[WORKSPACE_ENV_VAR] == "exported"
        assert current_workspace() == "default"
    finally:
        exit_workspace("exported")


# ---------------------------------------------------------------- two accounts of one connector

MUSE_POLICY = loopback_policy("telegram", "telegram-work", "mattermost-work")
"""The local servers are reachable for the vault entries of the accounts the tests sign in."""

_TOKENS = {"default": "7000000001:AAdefault-secret_x", "work": "7000000002:AAwork-secret_y"}


@pytest.fixture
def bot_api() -> Iterator[BotApiServer]:
    """A local Bot API that records the token of every request."""
    yield from serve_bot_api()


def _telegram(bot_api: BotApiServer, account: str) -> dict[str, Any]:
    """Return the tools of a new Telegram agent built for *account*, as a run of it holds them."""
    with use_workspace(account):
        agent = TelegramAgent()
    agent._backend._api_base = bot_api.base_url
    return tools_by_name(agent)


def _sign_in_both(bot_api: BotApiServer) -> None:
    """Sign ``default`` and ``work`` in with a token each; a new agent of each asks with its own."""
    for account, token in _TOKENS.items():
        tools = _telegram(bot_api, account)
        assert "send_text" not in tools
        assert json.loads(tools["authenticate_telegram"](token))["ok"] is True
    for account, token in _TOKENS.items():
        assert json.loads(_telegram(bot_api, account)["check_telegram_auth"]())["ok"] is True
        asked = bot_api.requests[-1]
        assert (asked["api_method"], asked["token"]) == ("getMe", token)


def _send(bot_api: BotApiServer, account: str) -> Any:
    """Send a message with a new agent of *account*; return the answer and the token it carried."""
    before = len(bot_api.requests)
    answer = json.loads(_telegram(bot_api, account)["send_text"]("777", "hi"))
    sent = [r["token"] for r in bot_api.requests[before:] if r["api_method"] == "sendMessage"]
    return answer, sent


def test_two_telegram_accounts_in_files(bot_api: BotApiServer, isolated_kiss_home: Path) -> None:
    _sign_in_both(bot_api)
    telegram_dir = isolated_kiss_home / "third_party_agents" / "telegram"
    work_config = telegram_dir / "accounts" / "work" / "config.json"
    for config, account in ((telegram_dir / "config.json", "default"), (work_config, "work")):
        assert json.loads(config.read_text()) == {"bot_token": _TOKENS[account]}
    for account, token in _TOKENS.items():
        assert _send(bot_api, account) == ({"ok": True, "message_id": 77}, [token])

    # Signing ``work`` out takes nothing from ``default``.
    assert "cleared" in _telegram(bot_api, "work")["clear_telegram_auth"]()
    assert not work_config.exists()
    assert "Not authenticated" in _telegram(bot_api, "work")["check_telegram_auth"]()
    assert _send(bot_api, "default") == ({"ok": True, "message_id": 77}, [_TOKENS["default"]])


def test_two_telegram_accounts_in_the_vault(
    muse_env: Path, bot_api: BotApiServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sign_in_both(bot_api)
    # Each account has a vault entry of its own, and no token is in a file.
    assert enrolled_services() == ["telegram", "telegram-work"]
    assert not list((muse_env / "third_party_agents").rglob("config.json"))
    assert auth_status.connected_accounts("telegram") == ["default", "work"]

    # A write needs a grant, and each account's grants are its own.
    denied, sent = _send(bot_api, "default")
    assert "requires user approval" in denied["error"] and sent == []
    grant("telegram", "write", "session")
    assert _send(bot_api, "default") == ({"ok": True, "message_id": 77}, [_TOKENS["default"]])
    denied, sent = _send(bot_api, "work")
    assert "requires user approval" in denied["error"] and sent == []
    assert "muse_auth grant telegram-work write" in denied["error"]
    with use_workspace("work"):
        grant("telegram", "write", "session")
    assert _send(bot_api, "work") == ({"ok": True, "message_id": 77}, [_TOKENS["work"]])

    # Signing ``work`` out takes nothing from ``default``.
    assert "cleared" in _telegram(bot_api, "work")["clear_telegram_auth"]()
    assert enrolled_services() == ["telegram"]
    assert "Not authenticated" in _telegram(bot_api, "work")["check_telegram_auth"]()
    assert _send(bot_api, "default") == ({"ok": True, "message_id": 77}, [_TOKENS["default"]])

    # The probe reads the accounts off the vault, and the disconnect takes the account's entry:
    # with Muse-auth switched off too, or the sign-in is back once it is switched on again.
    assert _telegram_row()["accounts"] == ["default"]
    assert json.loads(_telegram(bot_api, "work")["authenticate_telegram"](_TOKENS["work"]))["ok"]
    monkeypatch.setenv("KISS_MUSE_AUTH", "0")
    assert auth_status.disconnect_channel("telegram", "work") == ""
    monkeypatch.setenv("KISS_MUSE_AUTH", "1")
    assert enrolled_services() == ["telegram"]
    assert auth_status.disconnect("telegram") == ""
    assert enrolled_services() == []

    # A sign-in another program saves while a disconnect runs.  The disconnect of ``default``
    # takes the vault entry it found (its tool leaves the entry while Muse-auth is off), never
    # one saved since: that sign-in stays whole.  A named account is deleted with what is
    # saved until its folder goes: the vault entry goes last.
    work_dir = muse_env / "third_party_agents" / "telegram" / "accounts" / "work"
    assert _sign_in_while_disconnecting(bot_api, "default", clear_credentials, monkeypatch) == [""]
    assert enrolled_services() == ["telegram"] and _telegram_row()["accounts"] == ["default"]
    assert _sign_in_while_disconnecting(bot_api, "work", shutil.rmtree) == [""]
    assert enrolled_services() == ["telegram"] and not work_dir.exists()
    assert _telegram_row()["accounts"] == ["default"]
    monkeypatch.setenv("KISS_MUSE_AUTH", "0")  # the entry the disconnect found goes with it
    assert auth_status.disconnect_channel("telegram") == ""
    monkeypatch.setenv("KISS_MUSE_AUTH", "1")
    assert enrolled_services() == []

    # The vault entry of a named account goes within the one step of its deletion: a tick
    # of its gateway that starts before the entry is gone waits, or it would work with the
    # deleted account's credential and leave a state of it behind.
    assert json.loads(_telegram(bot_api, "work")["authenticate_telegram"](_TOKENS["work"]))["ok"]
    with use_workspace("work"):
        state = derive_state_path(TelegramAgent, "Telegram", "work", "room")
    backend, processed, tick = _tick_of_work(state)
    answers: list[str] = []
    deletion = threading.Thread(
        target=_collect, args=(answers, auth_status.disconnect_channel, "telegram", "work")
    )
    at_entry = Pause(clear_credentials.__code__, any_call)
    at_poll = Pause(RecordingBackend.poll_messages.__code__, any_call)
    waiting = threading.Event()
    at_lock = Pause(_STATE_CHANGES, functools.partial(noted_on, tick, waiting))
    monkeypatch.setenv("KISS_MUSE_AUTH", "0")  # the tool leaves the entry to the deletion
    try:
        with Pauses(at_entry, at_poll, at_lock):
            deletion.start()
            assert at_entry.paused.wait(30) and not work_dir.exists()
            tick.start()
            # The tick asks for the lock the held deletion has, and polls nothing.
            assert waiting.wait(30) and not at_poll.paused.is_set()
    finally:
        _join(deletion, tick)
    assert not at_entry.expired, "the deletion went on before the tick asked for the lock"
    monkeypatch.setenv("KISS_MUSE_AUTH", "1")
    assert (answers, processed, backend.polled_oldest) == ([""], [0], ["0"])
    assert enrolled_services() == []
    shutil.rmtree(work_dir)  # what the tick of a gateway that nobody stopped made anew

    # A config another program writes again while the tool is still clearing (it takes the
    # vault entry after the file) is not one the tool left: the disconnect went through.
    telegram_sea._config.save({"bot_token": _TOKENS["default"]})
    config = telegram_sea._config.path
    text = config.read_text()
    answers = []
    deletion = threading.Thread(
        target=_collect, args=(answers, auth_status.disconnect_channel, "telegram")
    )
    try:
        with Pause(clear_credentials.__code__, any_call) as at_vault:
            deletion.start()
            assert at_vault.paused.wait(30) and not config.exists()
            config.write_text(text)
    finally:
        _join(deletion)
    assert answers == [""] and config.read_text() == text


# ---------------------------------------------------------------- the probe and the disconnect


def _telegram_row() -> dict[str, Any]:
    """Return Telegram's row of the status probe, run as the daemon runs it (a subprocess)."""
    return next(row for row in auth_status.probe_statuses() if row["name"] == "telegram")


def _collect(results: list[Any], fn: Callable[..., Any], *args: Any) -> None:
    """Append what ``fn(*args)`` returns to *results*: the target of a thread."""
    results.append(fn(*args))


def _is_local(name: str, value: object, frame_locals: dict[str, Any]) -> bool:
    """Match an entry whose local *name* is *value*."""
    return frame_locals.get(name) == value


def _locks(path: Path, frame_locals: dict[str, Any]) -> bool:
    """Match the entry of ``lock_exclusive`` that locks the open file at *path*."""
    target = frame_locals["target"]
    opened = target if isinstance(target, int) else target.fileno()
    return path.exists() and os.path.samefile(opened, path)


def _note_states(states: list[Path], seen: list[bool], frame_locals: dict[str, Any]) -> bool:
    """Note at each move of a file back from its other name whether all *states* are there.

    For ``Path.replace``; it holds no thread.
    """
    if frame_locals["self"].suffix == ".aside":
        seen.append(all(state.exists() for state in states))
    return False


def _sign_in_while_disconnecting(
    bot_api: BotApiServer,
    account: str,
    held: Callable[..., Any],
    muse: pytest.MonkeyPatch | None = None,
) -> list[str]:
    """Sign *account* of Telegram in again while its disconnect is held at the entry of *held*.

    With *muse*, the disconnect runs with Muse-auth switched off and
    the sign-ins with it on.

    Returns:
        What the disconnect answered.
    """
    sign_in = _telegram(bot_api, account)["authenticate_telegram"]
    assert json.loads(sign_in(_TOKENS[account]))["ok"]
    answers: list[str] = []
    deletion = threading.Thread(
        target=_collect, args=(answers, auth_status.disconnect_channel, "telegram", account)
    )
    with Pause(held.__code__, any_call) as pause:
        if muse is not None:
            muse.setenv("KISS_MUSE_AUTH", "0")
        deletion.start()
        assert pause.paused.wait(30)
        if muse is not None:
            muse.setenv("KISS_MUSE_AUTH", "1")
        assert json.loads(sign_in(_TOKENS[account]))["ok"]
    deletion.join(30)
    return answers


def test_probe_lists_the_accounts_and_disconnect_forgets_one(
    bot_api: BotApiServer, isolated_kiss_home: Path
) -> None:
    _sign_in_both(bot_api)
    row = {"name": "telegram", "label": "Telegram", "authenticated": True, "error": ""}
    row["gateway"] = True
    assert auth_status.channel_status("telegram") == {**row, "accounts": ["default", "work"]}
    assert _telegram_row() == {**row, "accounts": ["default", "work"]}
    assert auth_status.connected_accounts("telegram") == ["default", "work"]

    # What is no account name is refused before a path is made of it.
    for name in ("../../telegram", "My Team"):
        refusal = f"ValueError: {name!r} {_NOT_A_NAME}"
        assert auth_status.disconnect_channel("telegram", name) == refusal
    telegram_dir = isolated_kiss_home / "third_party_agents" / "telegram"
    # Before anything is cleared, every lock file of the account's gateways is moved to a
    # name beside it and back.  One that cannot be moved cannot be removed either (on
    # Windows a file that a tick holds open): the disconnect stops there, all in place.
    with use_workspace("work"):
        room, hall = (
            derive_state_path(TelegramAgent, "Telegram", "work", channel).with_suffix(".lock")
            for channel in ("room", "hall")
        )
    room.touch()
    hall.touch()
    room.with_suffix(".aside").mkdir()
    refusal = auth_status.disconnect_channel("telegram", "work")
    assert refusal.startswith(("IsADirectoryError: ", "PermissionError: "))
    assert auth_status.connected_accounts("telegram") == ["default", "work"]
    assert room.is_file() and hall.is_file() and not hall.with_suffix(".aside").exists()
    room.with_suffix(".aside").rmdir()
    if os.name == "posix" and os.geteuid() != 0:  # where a folder can be closed to its owner
        # What stops the removal of the account's folder is the answer as well.
        (telegram_dir / "accounts").chmod(0o500)
        try:
            refusal = auth_status.disconnect_channel("telegram", "work")
        finally:
            (telegram_dir / "accounts").chmod(0o700)
        assert refusal.startswith("PermissionError: ")
    assert auth_status.disconnect("telegram", "work") == ""  # the subprocess entry point
    assert not (telegram_dir / "accounts" / "work").exists()
    assert _telegram_row() == {**row, "accounts": ["default"]}
    # A named account is deleted with all that is in its folder, also a sign-in another
    # program saves there once the clear tool is through.
    assert _sign_in_while_disconnecting(bot_api, "work", shutil.rmtree) == [""]
    assert not (telegram_dir / "accounts" / "work").exists()
    assert _telegram_row() == {**row, "accounts": ["default"]}
    assert auth_status.disconnect_channel("telegram") == ""
    signed_out = {**row, "authenticated": False, "accounts": []}
    assert auth_status.channel_status("telegram") == signed_out


@pytest.fixture
def _work_gmail_sign_in_cancelled(google: GoogleServer) -> Iterator[None]:
    """Cancel the Gmail sign-in of ``work`` left under way, before the Google server goes."""
    yield
    with use_workspace("work"):
        ConsentSession.cancel_active("gmail")


@pytest.mark.usefixtures("_work_gmail_sign_in_cancelled")
def test_two_google_accounts_sign_in_side_by_side(
    google: GoogleServer, isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gmail_dir = isolated_kiss_home / "third_party_agents" / "gmail"
    with use_workspace("work"):
        sign_in(google, "gmail")
        assert _google_oauth.is_connected("gmail")
    assert not _google_oauth.is_connected("gmail")
    records = [path for path in gmail_dir.rglob("*") if path.is_file() and path.suffix != ".lock"]
    assert [path.parent for path in records] == [gmail_dir / "accounts" / "work"]
    # A sign-in under way is its account's: ``work`` neither collects nor cancels ``default``'s,
    # nor does a sign-in ``work`` starts meanwhile, though both wait on the one redirect port.
    started = _google_oauth.start_connect("gmail", "Gmail")
    with use_workspace("work"):
        assert "no sign-in in progress" in _google_oauth.finish_connect("gmail", "Gmail")["error"]
        ConsentSession.cancel_active("gmail")
        # ``default``'s listener hands ``work``'s sign-in the redirect that carries its state.
        approve(google, _google_oauth.start_connect("gmail", "Gmail"))
        assert finish("gmail")["ok"] is True
        started_work = _google_oauth.start_connect("gmail", "Gmail")
    approve(google, started)
    assert finish("gmail")["ok"] is True
    # ``default``'s sign-in hands its open listener to ``work``'s as it ends: the redirect
    # that follows at once is not refused.
    assert LoopbackPkceSession._port_owner is ConsentSession._active[("", "gmail", "work")]
    with use_workspace("work"):
        approve(google, started_work)
        assert finish("gmail")["ok"] is True
    assert LoopbackPkceSession._port_owner is None
    assert auth_status.connected_accounts("gmail") == ["default", "work"]
    # What an earlier version left in the folder all Google connectors share is not ``work``'s.
    shared = _google_oauth.service_dir("google") / "connection.json"
    shared.parent.mkdir(exist_ok=True)
    shared.write_text("{}")
    if os.name == "posix":  # where making a link needs no privilege
        # A disconnect that is refused ends no sign-in that is under way: the link in the
        # place of the record's lock file is seen before the sign-in is cancelled.
        with use_workspace("work"):
            started_work = _google_oauth.start_connect("gmail", "Gmail")
        lock = gmail_dir / "accounts" / "work" / "oauth.json.lock"
        lock.unlink()
        lock.symlink_to(isolated_kiss_home / "elsewhere.lock")
        refusal = f"ValueError: the account 'work' cannot be used: {lock} is a link"
        assert auth_status.disconnect_channel("gmail", "work") == refusal
        # Nor does it cut off a tick of the account's gateway that is under way: what the
        # tick saves at its end is saved.
        with use_workspace("work"):
            state = derive_state_path(GmailAgent, "Gmail", "work", "inbox")
        backend, processed, tick = _tick_of_work(state)
        with Pause(RecordingBackend.poll_messages.__code__, any_call) as pause:
            tick.start()
            assert pause.paused.wait(30)
            assert auth_status.disconnect_channel("gmail", "work") == refusal
        tick.join(30)
        assert (processed, load_channel_state(state)["cursor"]) == ([0], "after")
        # Nor a tick that locks its lock file in the instant the disconnect has it moved
        # aside: the tick looks for the file once the disconnect is through, and runs.
        backend, processed, tick = _tick_of_work(state)
        answers: list[str] = []
        deletion = threading.Thread(
            target=_collect, args=(answers, auth_status.disconnect_channel, "gmail", "work")
        )
        tick_lock = state.with_suffix(".lock")
        aside = functools.partial(_is_local, "self", tick_lock.with_suffix(".aside"))
        at_lock = Pause(lock_exclusive.__code__, functools.partial(_locks, tick_lock))
        moved = Pause(Path.replace.__code__, aside)
        looking = threading.Event()
        at_look = Pause(_STATE_CHANGES, functools.partial(noted_on, tick, looking))
        try:
            with Pauses(at_lock, moved, at_look):
                tick.start()
                assert at_lock.paused.wait(30)
                looking.clear()  # the tick has its lock file: what it asks for next is the look
                deletion.start()
                assert moved.paused.wait(30)
                at_lock.release()
                # Locked, it asks for the lock the held deletion has, to look for its file.
                assert looking.wait(30)
        finally:
            _join(deletion, tick)
        assert not (at_lock.expired or moved.expired), "a hold ran out before its release"
        assert (answers, processed, backend.polled_oldest) == ([refusal], [0], ["after"])
        lock.unlink()
        if os.geteuid() != 0:  # root opens what is closed to its owner
            # Nor is the sign-in ended by a disconnect that is refused where the lock file
            # is opened.
            lock.touch(mode=0o400)
            assert auth_status.disconnect_channel("gmail", "work").startswith("PermissionError: ")
            lock.unlink()
        with use_workspace("work"):
            approve(google, started_work)
            assert finish("gmail")["ok"] is True
            # The state of the account's gateway is not the connection's: the clear tool
            # leaves it, as it leaves that of ``default``.  The deletion takes it.
            _google_oauth.clear_connection("gmail")
            assert not _google_oauth.is_connected("gmail") and tick_lock.exists()
            assert load_channel_state(state)["cursor"] == "after"
            sign_in(google, "gmail")
    assert auth_status.disconnect_channel("gmail", "work") == ""
    assert auth_status.connected_accounts("gmail") == ["default"]
    assert not (gmail_dir / "accounts" / "work").exists() and shared.exists()
    if os.name == "posix" and os.geteuid() != 0:  # where a folder can be closed to its owner
        # ``default``'s clear empties the shared folder too.  Refused there, it has ended
        # no sign-in that is under way either: that is cancelled after all that can refuse.
        started = _google_oauth.start_connect("gmail", "Gmail")
        shared.parent.chmod(0o500)
        try:
            refusal = auth_status.disconnect_channel("gmail")
        finally:
            shared.parent.chmod(0o700)
        assert refusal.startswith("PermissionError: ") and shared.exists()
        assert _google_oauth.finish_connect("gmail", "Gmail").get("status") == "pending"
        approve(google, started)
        assert finish("gmail")["ok"] is True
    # Nor is the OAuth client all accounts share: only ``default``'s clear, which empties
    # the folders an earlier version kept one in, saves that client first.
    monkeypatch.delenv("KISS_GOOGLE_CLIENT_ID")
    monkeypatch.delenv("KISS_GOOGLE_CLIENT_SECRET")
    client = {"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET}
    earlier = shared.with_name("credentials.json")
    earlier.write_text(json.dumps({"installed": client}))
    client_file = shared.with_name("oauth_client.json")
    assert auth_status.disconnect_channel("gmail", "nosuch") == ""
    assert not client_file.exists() and earlier.exists() and shared.exists()
    assert not list((gmail_dir / "accounts").iterdir())
    assert auth_status.disconnect_channel("gmail") == ""
    assert read_json(client_file) == client
    assert not earlier.exists() and not shared.exists()


def test_recent_messages_are_read_account_by_account(
    mattermost: _Mattermost,  # noqa: F811 - the fixture
) -> None:
    with use_workspace("work"):
        _mattermost_signed_in(mattermost)
    sections: list[dict[str, Any]] = []
    _channel_sections("mattermost", _SINCE, 3, sections)
    # ``default`` is not signed in and has no section; ``work`` is read with its own sign-in.
    read = [(section["label"], section["error"], len(section["messages"])) for section in sections]
    assert read == [("Mattermost (work)", "", 3)]
    assert enrolled_services() == ["mattermost-work"]


# ---------------------------------------------------------------- every connector


def _tree(folder: Path) -> dict[str, bytes]:
    """Return every file under *folder* that is no lock file, with its content."""
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file() and path.suffix != ".lock"
    }


def _account_files(agent_cls: Any, module: Any, account: str) -> None:
    """Write every file *module*'s connector keeps for its account *account*.

    The sign-in (the config, Slack's token in the workspace's folder, Google
    Chat's key, a Google sign-in record), the device a named Signal account
    linked, and the state of the account's gateway with its lock file.
    """
    with use_workspace(account):
        for config in (getattr(module, "_config", None), getattr(module, "_webhook_config", None)):
            if config is not None:
                config.save({key: "x" for key in config.required_keys} or {"enabled": "true"})
        paths = [module._token_path(account)] if hasattr(module, "_token_path") else []
        if hasattr(module, "_service_account_path"):
            paths.append(module._service_account_path())
        if getattr(module, "_SERVICE", None) in _google_oauth.SCOPES:
            paths.append(_google_oauth._record_path(module._SERVICE))
        if hasattr(module, "_named_store") and account != "default":
            paths.append(module._named_store() / "data" / "accounts.json")
        if hasattr(module, "_make_backend"):
            label = agent_cls.__name__.removesuffix("Agent")  # Slack's state folder has its name
            state = derive_state_path(agent_cls, label, account, "room")
            paths += [state, state.with_suffix(".lock")]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")


@pytest.mark.parametrize(
    ("class_name", "module_path"), ALL_CHANNEL_AGENTS, ids=[name for name, _ in ALL_CHANNEL_AGENTS]
)
def test_every_connector_keeps_its_accounts_apart(
    class_name: str,
    module_path: str,
    isolated_kiss_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent_cls: Any = get_agent_class(class_name, module_path)
    module = sys.modules[module_path]
    _account_files(agent_cls, module, "default")
    connectors = isolated_kiss_home / "third_party_agents"
    before = _tree(connectors)
    assert before
    assert bool(agent_cls.one_account) == (class_name in ("IMessageAgent", "WhatsAppAgent"))
    if agent_cls.one_account:
        # A connector on the one identity of the machine's user has no other account:
        # no agent of one is built, and its CLI says why.  The reason is a sentence for
        # the Connectors window too, so only the CLI adds what to run instead.
        with use_workspace("work"), pytest.raises(ValueError) as refusal:
            agent_cls()
        assert str(refusal.value) == agent_cls.one_account
        assert "one account on this machine." in agent_cls.one_account
        assert "workspace" not in agent_cls.one_account
        monkeypatch.setattr(sys, "argv", ["kiss-x", "--workspace", "work", "-t", "hi"])
        with pytest.raises(SystemExit) as ended:
            module.main()
        assert ended.value.code == 1
        said = f"Error: {agent_cls.one_account} Run it without --workspace.\n"
        assert capsys.readouterr().out == said
    else:
        config = getattr(module, "_config", None)
        if config is not None:
            with use_workspace("work"):
                work_config = config.path
            assert work_config == config.path.parent / "accounts" / "work" / "config.json"
        # Forgetting ``work`` takes every file and folder of ``work`` and nothing of ``default``.
        _account_files(agent_cls, module, "work")
        assert _tree(connectors).keys() > before.keys()
        assert auth_status.has_account(agent_cls, "work")
        assert auth_status.forget_account(agent_cls, "work") == ""
        assert not auth_status.has_account(agent_cls, "work")
    assert _tree(connectors) == before
    assert not list(connectors.rglob("work")) and not list(connectors.rglob("*_work_*"))
    # Every connector's clear tool takes the config: one left on disk is a sign-in not forgotten.
    assert auth_status.has_account(agent_cls, "default") == hasattr(module, "_config")
    assert auth_status.forget_account(agent_cls, "default") == ""
    assert not auth_status.has_account(agent_cls, "default")


def test_a_deleted_slack_workspace_takes_its_gateway_state(isolated_kiss_home: Path) -> None:
    state_dir = isolated_kiss_home / "third_party_agents" / "channel_state" / "Slack"
    state = functools.partial(derive_state_path, slack_sea.SlackAgent, "Slack")
    # ``acme-dev``'s file names start like those ``acme`` has for a channel ``dev...``.
    gateways = [
        ("acme", "C0123"), ("acme", "dev_ops"), ("acme", "dev-ops"),
        ("acme-dev", "ops"), ("other", "C0123"),
    ]
    approved = {**default_channel_state(), "cursor": "7", "approved_users": ["U1"]}
    for workspace, channel in gateways:
        slack_sea._save_token("xoxp-x", workspace)
        save_channel_state(state(workspace, channel), approved)
        state(workspace, channel).with_suffix(".lock").touch()
    files = {gateway: state(*gateway) for gateway in gateways}
    assert {path.parent for path in files.values()} == {state_dir}

    # Deleting ``acme`` takes the files that are its own for certain: no other workspace's
    # name starts them, or their digest is that of ``acme`` and the channel in the name.
    # The check before it moves lock files only, which hold nothing: at every point at
    # which it could be cut short (a kill, a Stop), each state is in its place.
    in_place: list[bool] = []
    note = functools.partial(_note_states, list(files.values()), in_place)
    with Pause(Path.replace.__code__, note):
        assert auth_status.disconnect_channel("slack", "acme") == ""
    assert in_place and all(in_place)
    left = [gateway for gateway, path in files.items() if path.exists()]
    assert left == [("acme", "dev-ops"), ("acme-dev", "ops"), ("other", "C0123")]
    assert [path.with_suffix(".lock").exists() for path in files.values()] == [
        path.exists() for path in files.values()
    ]
    # The file that may be ``acme-dev``'s stays, and ``acme`` added again never reads it:
    # its state is in a folder of its own from now on.
    slack_sea._save_token("xoxp-y", "acme")
    own = state("acme", "dev-ops")
    assert own.parent.parent == state_dir and own.parent.name.startswith("workspace_")
    assert load_channel_state(own) == default_channel_state()
    save_channel_state(own, approved)
    other = files[("other", "C0123")]
    assert state("other", "C0123") == other  # never deleted: where it was
    if os.name == "posix" and os.geteuid() != 0:  # where a folder can be closed to its owner
        # Before one file goes, every lock file that is to go is moved to a name beside it
        # and back.  One that cannot be moved cannot be removed either (on Windows a file
        # that a tick holds open): the deletion stops there with nothing gone, neither the
        # sign-in nor a file in a folder that does allow it.
        older = files[("acme", "C0123")]  # where a gateway started before the deletion writes
        save_channel_state(older, approved)
        for path in (own, older):
            path.with_suffix(".lock").touch()
        state_dir.chmod(0o500)
        try:
            refusal = auth_status.disconnect_channel("slack", "acme")
            with pytest.raises(PermissionError), channel_state_lock(state("other", "C9"), False):
                pass  # nor can a lock file be made there
        finally:
            state_dir.chmod(0o700)
        assert refusal.startswith("PermissionError: ") and "acme" in slack_sea.accounts()
        assert own.with_suffix(".lock").exists() and load_channel_state(own) == approved
    # Deleted again, it loses that folder; ``acme-dev`` deleted takes what its name starts.
    assert auth_status.disconnect_channel("slack", "acme") == ""
    assert not own.exists() and not list(own.parent.iterdir())
    assert auth_status.disconnect_channel("slack", "acme-dev") == ""
    assert [gateway for gateway, path in files.items() if path.exists()] == [("other", "C0123")]
    assert load_channel_state(other) == approved
    # ``default`` is a workspace like the others: the disconnect deletes it with its state.
    slack_sea._save_token("xoxp-d", "default")
    of_default = state("default", "C0123")
    save_channel_state(of_default, approved)
    assert auth_status.disconnect_channel("slack") == ""
    assert not of_default.exists() and not slack_sea._token_path().parent.exists()
    slack_sea._save_token("xoxp-e", "default")
    assert load_channel_state(state("default", "C0123")) == default_channel_state()
    kept = [own.parent.name, other.name, other.with_suffix(".lock").name]
    assert sorted(path.name for path in state_dir.iterdir()) == sorted(kept)

    # A tick that starts while its workspace is being deleted reads the state once the
    # deletion is through, so nothing of what the workspace had.  The sign-in goes first,
    # so a gateway that is started meanwhile finds none to work with; the state after it.
    slack_sea._save_token("xoxp-x", "work")
    late = state("work", "C0123")
    save_channel_state(late, approved)
    backend, processed, tick = _tick_of_work(late)
    answers: list[str] = []
    deletion = threading.Thread(
        target=_collect, args=(answers, auth_status.disconnect_channel, "slack", "work")
    )
    sign_in = slack_sea._token_path("work").parent
    at_state = Pause(Path.unlink.__code__, functools.partial(_is_local, "self", late))
    at_sign_in = Pause(_RMTREE, functools.partial(_is_local, "path", sign_in))
    at_poll = Pause(RecordingBackend.poll_messages.__code__, any_call)
    waiting = threading.Event()
    at_lock = Pause(_STATE_CHANGES, functools.partial(noted_on, tick, waiting))
    try:
        with Pauses(at_sign_in, at_state, at_poll, at_lock):
            deletion.start()
            assert at_sign_in.paused.wait(30)
            tick.start()
            # It asks for the lock the held deletion has before it reads, and polls nothing,
            assert waiting.wait(30) and not at_poll.paused.is_set()
            # nor until the state is gone: with the sign-in deleted and the state still there,
            # it would read what the deleted workspace had.
            at_sign_in.release()
            assert at_state.paused.wait(30) and "work" not in slack_sea.accounts()
            assert late.exists() and not at_poll.paused.is_set()
    finally:
        _join(deletion, tick)
    assert not (at_sign_in.expired or at_state.expired), "a hold ran out before its release"
    assert (answers, processed, backend.polled_oldest) == ([""], [0], ["0"])
    assert load_channel_state(late) == {**default_channel_state(), "cursor": "after", "channel": ""}


def _slack_work() -> None:
    """Sign the Slack workspace ``work`` in, beside ``work-dev``, whose gateway of ``ops`` has run.

    The names of that gateway's files start like those of ``work``'s gateway of ``dev-ops``.
    """
    slack_sea._save_token("xoxp-x", "work")
    slack_sea._save_token("xoxp-x", "work-dev")
    state = derive_state_path(slack_sea.SlackAgent, "Slack", "work-dev", "ops")
    ChannelRunner(RecordingBackend(), "ops", "t", workspace="work-dev", state_path=state).run_once()


def _telegram_work() -> None:
    """Sign the Telegram account ``work`` in."""
    with use_workspace("work"):
        telegram_sea._config.save({"bot_token": _TOKENS["work"]})


def _tick_of_work(
    state: Path, channel: str = ""
) -> tuple[RecordingBackend, list[int], threading.Thread]:
    """Return a tick of the gateway of ``work`` whose state file is *state*, not yet started.

    With its backend, which notes the cursor of every poll, and the
    list its count of processed messages is appended to.
    """
    backend = RecordingBackend(cursor="after")
    runner = ChannelRunner(
        backend=backend, channel_name=channel, agent_name="t", workspace="work", state_path=state
    )
    processed: list[int] = []
    tick = threading.Thread(target=_collect, args=(processed, runner.run_once))
    return backend, processed, tick


@posix_only("an account is deleted while a tick holds its lock file open")
@pytest.mark.parametrize(
    "name, agent_cls, sign_in",
    [("slack", slack_sea.SlackAgent, _slack_work), ("telegram", TelegramAgent, _telegram_work)],
)
def test_a_tick_under_way_never_brings_back_the_state_of_a_deleted_account(
    name: str, agent_cls: Any, sign_in: Callable[[], None], isolated_kiss_home: Path
) -> None:
    label = agent_cls.__name__.removesuffix("Agent")
    folder = isolated_kiss_home / "third_party_agents" / name / "accounts" / "work"
    sign_in()
    with use_workspace("work"):
        state = derive_state_path(agent_cls, label, "work", "dev-ops")
    save_channel_state(state, {**default_channel_state(), "cursor": "before"})

    # The account is deleted while its gateway's tick is polling: the tick goes on, and
    # what it saves at its end does not bring the state back, nor the account's folder.
    # The tick recorded its channel in its state before it connected: the files are its
    # workspace's for certain, also where their names start like another workspace's (Slack).
    backend, processed, tick = _tick_of_work(state, "dev-ops")
    with Pause(RecordingBackend.poll_messages.__code__, any_call) as pause:
        tick.start()
        assert pause.paused.wait(30)
        assert auth_status.disconnect_channel(name, "work") == ""
    tick.join(30)
    assert (processed, backend.polled_oldest) == ([0], ["before"])
    assert not state.exists() and not state.with_suffix(".lock").exists() and not folder.exists()

    # Added again under the same name, the account starts from nothing, and its ticks save.
    sign_in()
    with use_workspace("work"):
        assert derive_state_path(agent_cls, label, "work", "dev-ops") == state
    backend, processed, tick = _tick_of_work(state, "dev-ops")
    tick.start()
    tick.join(30)
    assert (processed, backend.polled_oldest) == ([0], ["0"])
    assert load_channel_state(state) == {
        **default_channel_state(), "cursor": "after", "channel": "dev-ops"
    }

    # A tick that opened its lock file before the account was deleted and locks it after
    # holds no lock: it does not run, and it saves nothing.
    backend, processed, tick = _tick_of_work(state, "dev-ops")
    its_lock = functools.partial(_locks, state.with_suffix(".lock"))
    with Pause(lock_exclusive.__code__, its_lock) as pause:
        tick.start()
        assert pause.paused.wait(30)
        assert auth_status.disconnect_channel(name, "work") == ""
    tick.join(30)
    assert (processed, backend.polled_oldest) == ([0], [])
    assert not state.exists() and not state.with_suffix(".lock").exists() and not folder.exists()
    if name == "slack":  # it removes no folder (its deletion is held in the test above), and
        # left the state that is another workspace's for certain, by the channel it records
        other = derive_state_path(agent_cls, label, "work-dev", "ops")
        assert load_channel_state(other) == {**default_channel_state(), "channel": "ops"}

        # A state saved before ticks recorded their channel may be ``work-dev``'s by its
        # name: the deletion leaves it and gives ``work`` a folder of its own.  A tick that
        # locked it before the deletion and loads it after does not run on it, and the
        # account added again starts from nothing in its folder.
        sign_in()
        save_channel_state(state, {**default_channel_state(), "cursor": "before"})
        backend, processed, tick = _tick_of_work(state, "dev-ops")
        with Pause(_load_gateway_state.__code__, any_call) as pause:
            tick.start()
            assert pause.paused.wait(30)
            assert auth_status.disconnect_channel(name, "work") == ""
        tick.join(30)
        assert (processed, backend.polled_oldest) == ([0], [])
        assert load_channel_state(state)["cursor"] == "before"
        sign_in()
        with use_workspace("work"):
            fresh = derive_state_path(agent_cls, label, "work", "dev-ops")
        assert fresh.parent.parent == state.parent
        backend, processed, tick = _tick_of_work(fresh, "dev-ops")
        tick.start()
        tick.join(30)
        assert (processed, backend.polled_oldest) == ([0], ["0"])
        return

    # A tick that starts while the account's folder is being removed makes its lock file
    # when that is through: the removal finds no file made meanwhile in its way.
    sign_in()
    save_channel_state(state, {**default_channel_state(), "cursor": "before"})
    backend, processed, tick = _tick_of_work(state)
    answers: list[str] = []
    deletion = threading.Thread(
        target=_collect, args=(answers, auth_status.disconnect_channel, name, "work")
    )
    at_removal = Pause(_RMTREE, functools.partial(_is_local, "path", folder))
    at_poll = Pause(RecordingBackend.poll_messages.__code__, any_call)
    waiting = threading.Event()
    at_lock = Pause(_STATE_CHANGES, functools.partial(noted_on, tick, waiting))
    try:
        with Pauses(at_removal, at_poll, at_lock):
            deletion.start()
            assert at_removal.paused.wait(30)
            tick.start()
            # It asks for the lock the held deletion has before it makes its lock file.
            assert waiting.wait(30) and not at_poll.paused.is_set()
            assert not state.with_suffix(".lock").exists()
    finally:
        _join(deletion, tick)
    assert not at_removal.expired, "the removal went on before the tick asked for the lock"
    assert (answers, processed, backend.polled_oldest) == ([""], [0], ["0"])


class _TokenEndpoint(RecordingHandler):
    """A provider's token endpoint: every POST is answered with a rotated pair of tokens."""

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        self.record_request(self._read_raw().decode())
        rotated = {"access_token": "xoxp-rotated", "refresh_token": "next", "expires_in": 3600}
        self._json(200, {"ok": True, **rotated})


@contextlib.contextmanager
def _gateway_of_work(module: Any) -> Iterator[tuple[subprocess.Popen[str], Pause]]:
    """Run the gateway of the account ``work`` of *module*'s connector: its CLI, a process.

    Yields the process once its refresh of the token is held at the
    provider, with the hold.  On the way out the hold is released and
    the process, if it still runs, killed; it is reaped in either case.
    """
    command = [sys.executable, "-m", module.__name__, "--workspace", "work"]
    with Pause(_TokenEndpoint.do_POST.__code__, any_call) as at_refresh:
        gateway = subprocess.Popen(
            [*command, "--channel", "C0123456789", "--allow-users", "alice"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=source_pinned_env(),
        )
        try:
            assert at_refresh.paused.wait(60)
            yield gateway, at_refresh
        finally:
            at_refresh.release()
            if gateway.returncode is None:
                gateway.kill()
                gateway.communicate(timeout=30)


def _slack_rotating() -> Path:
    """Sign the Slack workspace ``work`` in, its token due for a refresh; return its folder."""
    slack_sea._save_token("xoxp-old", "work", refresh_token="xoxe-old", client_id="app")
    return slack_sea._token_path("work").parent


def _slack_anew() -> Path:
    """Sign ``work`` in anew, with a token that does not rotate; return its token file."""
    slack_sea._save_token("xoxp-new", "work")
    return slack_sea._token_path("work")


def _discord_rotating() -> Path:
    """Sign a user in to the Discord account ``work``, the token due; return its folder."""
    user = {"auth_mode": "user", "access_token": "old", "refresh_token": "r", "client_id": "app"}
    with use_workspace("work"):
        discord_sea._config.save({**user, "expires_at": "0"})
        return discord_sea._config.path.parent


def _discord_anew() -> Path:
    """Sign the Discord account ``work`` in anew, as a bot; return its config file."""
    with use_workspace("work"):
        discord_sea._config.save({"bot_token": "bot"})
        return discord_sea._config.path


@pytest.mark.parametrize(
    "name, module, base_url, sign_in, sign_in_anew, says, anew_status",
    [
        (
            *("slack", slack_sea, "KISS_SLACK_BASE_URL"),
            *(_slack_rotating, _slack_anew, "was signed out meanwhile", 0),
        ),
        (
            *("discord", discord_sea, "DISCORD_OAUTH_BASE"),
            *(_discord_rotating, _discord_anew, "needs a Discord bot token", 1),
        ),
    ],
    ids=["slack", "discord"],
)
def test_a_token_refreshed_for_a_sign_in_that_is_gone_is_not_saved(
    name: str,
    module: Any,
    base_url: str,
    sign_in: Callable[[], Path],
    sign_in_anew: Callable[[], Path],
    says: str,
    anew_status: int,
    isolated_kiss_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The gateway of ``work`` is started while the account's token is due, so its first
    # request has the token refreshed, and the account is deleted before the provider
    # answers.  The answer is for a sign-in that is no longer stored, and is not saved:
    # the account is not back, nor its folder, and no request is made with the new token.
    folder = sign_in()
    with recording_server(_TokenEndpoint) as provider:
        monkeypatch.setenv(base_url, provider.base_url)
        with _gateway_of_work(module) as (gateway, at_refresh):
            assert auth_status.disconnect_channel(name, "work") == ""
            assert auth_status.connected_accounts(name) == [] and not folder.exists()
            at_refresh.release()
            output = gateway.communicate(timeout=60)[0]
        assert gateway.returncode == 1 and says in output
        assert auth_status.connected_accounts(name) == [] and not folder.exists()
        # Signed in anew before the provider answers, the account keeps that sign-in: the
        # answer is for the one it replaced, and is not saved over it.
        sign_in()
        with _gateway_of_work(module) as (gateway, at_refresh):
            config = sign_in_anew()
            anew = config.read_text()
            at_refresh.release()
            gateway.communicate(timeout=60)
        assert gateway.returncode == anew_status and config.read_text() == anew
    assert not [request for request in provider.requests if "rotated" in request["authorization"]]


def test_a_slack_token_moved_into_the_vault_goes_with_its_workspace(muse_env: Path) -> None:
    # With Muse-auth switched on, the first client of ``work`` moves the token file of an
    # earlier sign-in into the vault.  The removal of the workspace waits for the move and
    # takes the vault entry: a token read before the removal is never enrolled after it.
    slack_sea._save_token("xoxp-x", "work")
    clients: list[Any] = []
    answers: list[str] = []
    wiring = threading.Thread(target=_collect, args=(clients, slack_sea._make_client, "work"))
    deletion = threading.Thread(
        target=_collect, args=(answers, auth_status.disconnect_channel, "slack", "work")
    )
    waiting = threading.Event()
    at_store = Pause(store_credentials.__code__, any_call)
    at_lock = Pause(_STATE_CHANGES, functools.partial(noted_on, deletion, waiting))
    try:
        with Pauses(at_store, at_lock):
            wiring.start()
            assert at_store.paused.wait(30)
            deletion.start()
            # The removal asks for the lock the held move has, and goes on once it is through.
            assert waiting.wait(30) and not answers
    finally:
        _join(wiring, deletion)
    assert not at_store.expired, "the move went on before the removal asked for the lock"
    assert len(clients) == 1 and clients[0] is not None
    assert answers == [""] and enrolled_services() == [] and slack_sea.accounts() == []


def test_a_listener_serves_the_account_it_was_started_for(isolated_kiss_home: Path) -> None:
    line_config.save({"channel_access_token": "tok", "channel_secret": "default-secret"})
    with use_workspace("work"):
        line_config.save({"channel_access_token": "tok", "channel_secret": "work-secret"})
        backend = LineChannelBackend()
        assert backend._start_webhook_server(0) is True
    try:
        server = backend._webhook_server
        assert server is not None
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        body = b'{"events": []}'
        answers = []
        for secret in ("work-secret", "default-secret"):
            signature = base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest())
            headers = {"X-Line-Signature": signature.decode()}
            answers.append(requests.post(url, data=body, headers=headers, timeout=10).status_code)
        # The request thread reads the webhook key of the account the listener is for.
        assert answers == [200, 401]
    finally:
        backend.disconnect()


def _tool_names(hook: Callable[[list], list], names: list[str]) -> None:
    """Append the names of the tools the staged SEA hook *hook* builds to *names*."""
    names.extend(tool.__name__ for tool in hook([]))


def test_a_run_builds_its_tools_for_the_account_of_its_workspace(
    bot_api: BotApiServer, isolated_kiss_home: Path, tmp_path: Path
) -> None:
    signed_in = json.loads(_telegram(bot_api, "work")["authenticate_telegram"](_TOKENS["work"]))
    assert signed_in["ok"] is True
    server = AgentServer(printer=JsonPrinter())
    run = {"type": "run", "tabId": "t", "prompt": "hi", "workDir": str(tmp_path)}
    built: dict[str, list[str]] = {"work": [], "": []}
    for workspace, names in built.items():
        cmd = {**run, "seaPath": str(telegram_sea.__file__), "workspace": workspace}
        server._apply_sea(cmd)
        try:
            # The run calls the hook later, on a thread of its own.
            _in_new_thread(_tool_names, cmd["toolsHook"], names)
        finally:
            exit_workspace(held_workspace())
    # Only ``work`` is signed in: its run holds the sending tools, the default account's does not.
    assert "send_text" in built["work"] and "send_text" not in built[""]
    assert "authenticate_telegram" in built[""]

    if not singularity.installed():
        return  # a machine of one user has no guest: nothing is done for one there
    # A guest's run of Slack, which names its workspaces itself: the thread that
    # entered the workspace holds it, and the hook builds its tools on another one.
    guest = UserContext("guest@example.com", tmp_path / "store", tmp_path / "home")
    slack_tools: list[str] = []
    with user_context.use(guest):
        slack_sea._save_token("xoxp-guest", "work")
        cmd = {**run, "seaPath": str(slack_sea.__file__), "workspace": "work"}
        server._apply_sea(cmd)
        try:
            in_guest_context = contextvars.copy_context().run
            _in_new_thread(in_guest_context, _tool_names, cmd["toolsHook"], slack_tools)
        finally:
            exit_workspace(held_workspace())
    assert "post_message" in slack_tools


# ---------------------------------------------------------------- the command line


def _cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *argv: str
) -> tuple[int, str]:
    """Run ``kiss-telegram`` with *argv* in this process; return its exit code and its output."""
    monkeypatch.setattr(sys, "argv", ["kiss-telegram", *argv])
    code = 0
    try:
        telegram_sea.main()
    except SystemExit as ended:
        code = int(ended.code or 0)
    return code, capsys.readouterr().out


def test_cli_works_on_the_account_of_its_workspace_flag(
    bot_api: BotApiServer,
    isolated_kiss_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _sign_in_both(bot_api)
    work_dir = isolated_kiss_home / "third_party_agents" / "telegram" / "accounts" / "work"
    run = functools.partial(_cli, monkeypatch, capsys)
    assert run("--list-workspaces") == (0, "default\nwork\n")

    # ``-t`` launches the task with the account as the run's workspace.
    with serve_recording_daemon(_kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE") as daemon:
        assert run("--workspace", "work", "-t", "say hi")[0] == 0
        assert run("-t", "say hi")[0] == 0
        refused = run("--workspace", "My Team", "-t", "say hi")
        assert refused == (1, f"Error: 'My Team' {_NOT_A_NAME}\n")
        assert [command["workspace"] for command in daemon.run_commands] == ["work", "default"]
    assert current_workspace() == "default"  # the process's account is taken back

    # A gateway flag works on the account's state file, next to the account's config.
    assert run("--workspace", "work", "--channel", "777", "--list-pending") == (0, "")
    assert [path.name for path in work_dir.glob("channel_state_work_777_*")] != []
    with use_workspace("work"):
        assert derive_state_path(TelegramAgent, "Telegram", "work", "777").parent == work_dir
        assert channel_override_config(TelegramAgent) == {"bot_token": _TOKENS["work"]}
        # Slack keeps its workspaces itself, and the state of each where it has always been.
        slack_state = derive_state_path(slack_sea.SlackAgent, "Slack", "work", "777").parent
        assert slack_state == isolated_kiss_home / "third_party_agents" / "channel_state" / "Slack"

    assert run("--delete-workspace", "nosuch") == (1, "Account 'nosuch' not found.\n")
    assert run("--delete-workspace", "../x") == (1, f"Error: '../x' {_NOT_A_NAME}\n")
    assert run("--delete-workspace", "work") == (0, "Account 'work' deleted.\n")
    assert not work_dir.exists()
    assert run("--list-workspaces") == (0, "default\n")
    assert run("--delete-workspace", "default") == (0, "Account 'default' deleted.\n")
    assert run("--list-workspaces") == (0, "No accounts are connected.\n")


# ---------------------------------------------------------------- the vault's rules


def test_an_accounts_vault_service_has_the_rules_of_its_root() -> None:
    roots = sorted(SERVICE_HOSTS.keys() | TOKEN_ENDPOINT_HOSTS.keys())
    assert roots and not [root for root in roots if "-" in root]
    requests_ = [
        ("GET", "/x"), ("DELETE", "/x"), ("POST", "/api/chat.postMessage"),
        ("POST", "/api/conversations.history"), ("POST", "/bot1:x/getMe"),
        ("POST", "/bot1:x/sendMessage"), ("POST", "/v2/scrape"), ("POST", "/device/state"),
    ]
    for root in roots:
        account = channel_accounts.service(root, "work")
        assert (account, service_root(account)) == (f"{root}-work", root)
        assert builtin_hosts(account) == builtin_hosts(root)
        for host in TOKEN_ENDPOINT_HOSTS.get(root, ()):
            assert valid_token_endpoint(account, f"https://{host}/token")
        assert not valid_token_endpoint(account, "https://token.example.com/token")
        for method, path in requests_:
            assert request_action(account, method, path) == request_action(root, method, path)
        # Its policy entry and its grants are its own.
        assert (policy_service(account), scratch_root(account)) == (account, "")
    # A scratch enrollment and a Slack workspace keep their meaning.
    scratch = "telegram-pending-0123456789abcdef"
    assert (service_root(scratch), scratch_root(scratch), policy_service(scratch)) == (
        "telegram", "telegram", "telegram",
    )
    workspace = "slack-my_team-1a2b3c"
    assert (service_root(workspace), policy_service(workspace)) == ("slack", workspace)
    # What is no known connector's is nobody's.
    assert service_root("unknown-work") == "unknown-work"
    assert builtin_hosts("unknown-work") == ()
